"""Neural Transformer translation engine supporting English, Hindi, and Marathi."""

from __future__ import annotations

import gc
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


SUPPORTED_LANGUAGES: Dict[str, Dict[str, str]] = {
    "en": {
        "code": "en",
        "name": "English",
        "native_name": "English",
        "nllb_code": "eng_Latn",
    },
    "hi": {
        "code": "hi",
        "name": "Hindi",
        "native_name": "हिन्दी",
        "nllb_code": "hin_Deva",
    },
    "mr": {
        "code": "mr",
        "name": "Marathi",
        "native_name": "मराठी",
        "nllb_code": "mar_Deva",
    },
}

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_NAME = os.getenv("TRANSLATOR_MODEL_NAME", "facebook/nllb-200-distilled-600M")
DEFAULT_CT2_DIR = Path(
    os.getenv(
        "TRANSLATOR_CT2_DIR",
        str(BASE_DIR / "models" / "nllb-200-distilled-600M-ct2-int8"),
    )
)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।])\s+")


@dataclass
class TranslationResult:
    """Result returned by a translation call."""

    translated_text: str
    source_lang: str
    target_lang: str
    model_name: str
    device: str
    quantized: bool
    elapsed_ms: float


def split_paragraph_into_chunks(paragraph: str, max_chars: int = 450) -> List[str]:
    """Split a paragraph into sentence-aligned chunks under max_chars."""
    stripped = paragraph.strip()
    if not stripped:
        return []
    if len(stripped) <= max_chars:
        return [stripped]

    sentences = SENTENCE_SPLIT_RE.split(stripped)
    chunks: List[str] = []
    current = ""

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue

        if len(sentence) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            # Fall back to word boundaries for very long unpunctuated segments.
            words = sentence.split()
            word_buf = ""
            for word in words:
                candidate = f"{word_buf} {word}".strip() if word_buf else word
                if len(candidate) <= max_chars:
                    word_buf = candidate
                else:
                    if word_buf:
                        chunks.append(word_buf)
                    word_buf = word
            if word_buf:
                chunks.append(word_buf)
            continue

        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = sentence

    if current:
        chunks.append(current)

    return chunks


class TransformerTranslator:
    """Thread-safe Seq2Seq Transformer translator backed by NLLB-200 (CTranslate2 INT8 / PyTorch)."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        ct2_model_dir: Optional[Path] = DEFAULT_CT2_DIR,
        quantize_cpu: Optional[bool] = None,
    ) -> None:
        self.model_name = model_name
        self.ct2_model_dir = Path(ct2_model_dir) if ct2_model_dir is not None else None
        if quantize_cpu is None:
            self._want_quantize = os.getenv("TRANSLATOR_QUANTIZE", "1").lower() in {
                "1",
                "true",
                "yes",
            }
        else:
            self._want_quantize = quantize_cpu

        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()

        self._tokenizer = None
        self._ct2_translator = None
        self._model = None
        self._torch = None

        self.status: str = "unloaded"  # unloaded | loading | ready | error
        self.error_message: Optional[str] = None
        self.device: str = "cpu"
        self.quantized: bool = False
        self.backend: str = "unloaded"

    def is_ready(self) -> bool:
        has_engine = self._ct2_translator is not None or self._model is not None
        return self.status == "ready" and has_engine and self._tokenizer is not None

    def get_languages(self) -> List[Dict[str, str]]:
        return [
            {
                "code": info["code"],
                "name": info["name"],
                "native_name": info["native_name"],
            }
            for info in SUPPORTED_LANGUAGES.values()
        ]

    def get_status(self) -> Dict[str, object]:
        return {
            "status": self.status,
            "model_name": self.model_name,
            "device": self.device,
            "quantized": self.quantized,
            "backend": self.backend,
            "error": self.error_message,
            "languages": self.get_languages(),
        }

    def start_background_load(self) -> None:
        """Start loading the Transformer weights in a daemon thread if not already loaded."""
        if self.status in {"loading", "ready"}:
            return
        thread = threading.Thread(target=self._safe_load, daemon=True, name="model-loader")
        thread.start()

    def _safe_load(self) -> None:
        try:
            self.load()
        except Exception as exc:  # pragma: no cover - defensive logging
            self.status = "error"
            self.error_message = str(exc)

    def _load_tokenizer(self):
        from transformers import AutoTokenizer

        try:
            return AutoTokenizer.from_pretrained(self.model_name, local_files_only=True)
        except OSError:
            return AutoTokenizer.from_pretrained(self.model_name)

    def _has_ct2_model(self) -> bool:
        return (
            self.ct2_model_dir is not None
            and (self.ct2_model_dir / "model.bin").is_file()
        )

    def load(self) -> None:
        """Load tokenizer and Transformer seq2seq engine into memory."""
        if self.is_ready():
            return

        with self._load_lock:
            if self.is_ready():
                return

            self.status = "loading"
            self.error_message = None

            try:
                tokenizer = self._load_tokenizer()

                # Prefer low-memory CTranslate2 INT8 engine on CPU to avoid OOM spikes.
                if self._has_ct2_model():
                    import ctranslate2

                    threads = min(4, os.cpu_count() or 4)
                    ct2_translator = ctranslate2.Translator(
                        str(self.ct2_model_dir),
                        device="cpu",
                        compute_type="int8",
                        intra_threads=threads,
                        inter_threads=1,
                    )
                    self._tokenizer = tokenizer
                    self._ct2_translator = ct2_translator
                    self.device = "cpu"
                    self.quantized = True
                    self.backend = "ctranslate2"
                    self.status = "ready"
                    return

                import torch
                from transformers import AutoModelForSeq2SeqLM

                self._torch = torch
                self.device = "cuda" if torch.cuda.is_available() else "cpu"

                try:
                    model = AutoModelForSeq2SeqLM.from_pretrained(
                        self.model_name,
                        low_cpu_mem_usage=True,
                        local_files_only=True,
                    )
                except OSError:
                    model = AutoModelForSeq2SeqLM.from_pretrained(
                        self.model_name,
                        low_cpu_mem_usage=True,
                    )
                model.eval()

                if self.device == "cuda":
                    model = model.to("cuda")
                    self.quantized = False
                elif self._want_quantize:
                    quantize_fn = getattr(
                        getattr(torch, "ao", torch).quantization,
                        "quantize_dynamic",
                        None,
                    )
                    if quantize_fn is not None:
                        model = quantize_fn(model, {torch.nn.Linear}, dtype=torch.qint8)
                        self.quantized = True
                        gc.collect()

                self._tokenizer = tokenizer
                self._model = model
                self.backend = "pytorch"
                self.status = "ready"
            except Exception as exc:
                self.status = "error"
                self.error_message = str(exc)
                raise

    def _resolve_target_bos_id(self, nllb_code: str) -> int:
        assert self._tokenizer is not None
        token_id = self._tokenizer.convert_tokens_to_ids(nllb_code)
        if token_id is None or token_id == self._tokenizer.unk_token_id:
            lang_map = getattr(self._tokenizer, "lang_code_to_id", None)
            if isinstance(lang_map, dict) and nllb_code in lang_map:
                return int(lang_map[nllb_code])
            raise ValueError(f"Unsupported target language token: {nllb_code}")
        return int(token_id)

    def _translate_chunk_ct2(self, chunk: str, src_nllb: str, tgt_nllb: str) -> str:
        assert self._tokenizer is not None and self._ct2_translator is not None

        self._tokenizer.src_lang = src_nllb
        token_ids = self._tokenizer.encode(chunk, truncation=True, max_length=512)
        source_tokens = self._tokenizer.convert_ids_to_tokens(token_ids)
        max_decoding_length = min(512, max(64, len(source_tokens) * 2 + 32))

        results = self._ct2_translator.translate_batch(
            [source_tokens],
            target_prefix=[[tgt_nllb]],
            beam_size=4,
            max_decoding_length=max_decoding_length,
        )
        hyp_tokens = results[0].hypotheses[0]
        if hyp_tokens and hyp_tokens[0] == tgt_nllb:
            hyp_tokens = hyp_tokens[1:]
        output_ids = self._tokenizer.convert_tokens_to_ids(hyp_tokens)
        return self._tokenizer.decode(output_ids, skip_special_tokens=True).strip()

    def _translate_chunk_pytorch(self, chunk: str, src_nllb: str, tgt_nllb: str) -> str:
        assert self._tokenizer is not None and self._model is not None and self._torch is not None

        self._tokenizer.src_lang = src_nllb
        inputs = self._tokenizer(
            chunk,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )
        if self.device == "cuda":
            inputs = {k: v.to("cuda") for k, v in inputs.items()}

        forced_bos_token_id = self._resolve_target_bos_id(tgt_nllb)
        input_len = int(inputs["input_ids"].shape[-1])
        max_new_tokens = min(512, max(64, input_len * 2 + 32))

        with self._torch.inference_mode():
            generated_tokens = self._model.generate(
                **inputs,
                forced_bos_token_id=forced_bos_token_id,
                max_length=None,
                max_new_tokens=max_new_tokens,
                num_beams=4,
                early_stopping=True,
            )

        return self._tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0].strip()

    def _translate_chunk(self, chunk: str, src_nllb: str, tgt_nllb: str) -> str:
        if self._ct2_translator is not None:
            return self._translate_chunk_ct2(chunk, src_nllb, tgt_nllb)
        return self._translate_chunk_pytorch(chunk, src_nllb, tgt_nllb)

    def translate(self, text: str, source_lang: str, target_lang: str) -> TranslationResult:
        """Translate text from source_lang to target_lang using the loaded Transformer."""
        if source_lang not in SUPPORTED_LANGUAGES:
            raise ValueError(
                f"Unsupported source language '{source_lang}'. "
                f"Supported: {', '.join(SUPPORTED_LANGUAGES)}"
            )
        if target_lang not in SUPPORTED_LANGUAGES:
            raise ValueError(
                f"Unsupported target language '{target_lang}'. "
                f"Supported: {', '.join(SUPPORTED_LANGUAGES)}"
            )

        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Input text cannot be empty.")

        start = time.perf_counter()

        if source_lang == target_lang:
            elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
            return TranslationResult(
                translated_text=cleaned,
                source_lang=source_lang,
                target_lang=target_lang,
                model_name=self.model_name,
                device=self.device,
                quantized=self.quantized,
                elapsed_ms=elapsed_ms,
            )

        if not self.is_ready():
            self.load()

        src_nllb = SUPPORTED_LANGUAGES[source_lang]["nllb_code"]
        tgt_nllb = SUPPORTED_LANGUAGES[target_lang]["nllb_code"]

        paragraphs = text.splitlines()
        translated_paragraphs: List[str] = []

        with self._infer_lock:
            for paragraph in paragraphs:
                chunks = split_paragraph_into_chunks(paragraph)
                if not chunks:
                    translated_paragraphs.append("")
                    continue
                translated_chunks = [
                    self._translate_chunk(chunk, src_nllb, tgt_nllb) for chunk in chunks
                ]
                translated_paragraphs.append(" ".join(part for part in translated_chunks if part))

        output_text = "\n".join(translated_paragraphs).strip()
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)

        return TranslationResult(
            translated_text=output_text,
            source_lang=source_lang,
            target_lang=target_lang,
            model_name=self.model_name,
            device=self.device,
            quantized=self.quantized,
            elapsed_ms=elapsed_ms,
        )
