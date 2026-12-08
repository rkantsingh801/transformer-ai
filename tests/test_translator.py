"""Unit and API tests for the AI Language Transformer application."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from app import create_app
from translator import (
    SUPPORTED_LANGUAGES,
    TransformerTranslator,
    TranslationResult,
    split_paragraph_into_chunks,
)


class ChunkingTests(unittest.TestCase):
    def test_empty_and_whitespace(self) -> None:
        self.assertEqual(split_paragraph_into_chunks("   "), [])

    def test_short_paragraph_single_chunk(self) -> None:
        text = "Hello world. How are you?"
        self.assertEqual(split_paragraph_into_chunks(text, max_chars=100), [text])

    def test_splits_long_sentences(self) -> None:
        text = "First sentence here. Second sentence here. Third sentence here."
        chunks = split_paragraph_into_chunks(text, max_chars=42)
        self.assertGreaterEqual(len(chunks), 2)
        self.assertEqual(" ".join(chunks), text)

    def test_splits_devanagari_sentences(self) -> None:
        text = "पहला वाक्य यहाँ है। दूसरा वाक्य यहाँ है। तीसरा वाक्य यहाँ है।"
        chunks = split_paragraph_into_chunks(text, max_chars=35)
        self.assertGreaterEqual(len(chunks), 2)
        self.assertEqual(" ".join(chunks), text)

    def test_splits_long_unpunctuated_words(self) -> None:
        words = " ".join(["word"] * 30)
        chunks = split_paragraph_into_chunks(words, max_chars=30)
        self.assertTrue(all(len(c) <= 30 for c in chunks))
        self.assertEqual(" ".join(chunks), words)


class TranslatorEngineTests(unittest.TestCase):
    def test_supported_languages_include_en_hi_mr(self) -> None:
        self.assertEqual(set(SUPPORTED_LANGUAGES.keys()), {"en", "hi", "mr"})

    def test_validation_errors(self) -> None:
        engine = TransformerTranslator()
        with self.assertRaises(ValueError):
            engine.translate("Hello", "fr", "hi")
        with self.assertRaises(ValueError):
            engine.translate("Hello", "en", "de")
        with self.assertRaises(ValueError):
            engine.translate("   ", "en", "hi")

    def test_same_language_passthrough(self) -> None:
        engine = TransformerTranslator()
        result = engine.translate("  Namaste India  ", "en", "en")
        self.assertEqual(result.translated_text, "Namaste India")
        self.assertEqual(result.source_lang, "en")
        self.assertEqual(result.target_lang, "en")

    def test_translate_multiline_with_mocked_transformer(self) -> None:
        engine = TransformerTranslator()
        engine.status = "ready"
        engine._model = MagicMock()
        engine._tokenizer = MagicMock()
        engine._translate_chunk = MagicMock(side_effect=lambda chunk, s, t: f"[{t}] {chunk}")

        result = engine.translate("Hello world.\n\nGood morning.", "en", "mr")
        self.assertEqual(
            result.translated_text,
            "[mar_Deva] Hello world.\n\n[mar_Deva] Good morning.",
        )
        self.assertEqual(engine._translate_chunk.call_count, 2)

    def test_translate_chunk_ct2_strips_target_prefix(self) -> None:
        engine = TransformerTranslator()
        tok = MagicMock()
        tok.encode.return_value = [10, 11]
        tok.convert_ids_to_tokens.return_value = ["▁Hello", "</s>"]
        tok.convert_tokens_to_ids.return_value = [20, 21]
        tok.decode.return_value = "नमस्ते"

        ct2 = MagicMock()
        hyp = MagicMock()
        hyp.hypotheses = [["hin_Deva", "▁नमस्ते", "</s>"]]
        ct2.translate_batch.return_value = [hyp]

        engine._tokenizer = tok
        engine._ct2_translator = ct2
        engine.status = "ready"

        out = engine._translate_chunk("Hello", "eng_Latn", "hin_Deva")
        self.assertEqual(out, "नमस्ते")
        tok.convert_tokens_to_ids.assert_called_once_with(["▁नमस्ते", "</s>"])


class ApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.mock_engine = MagicMock(spec=TransformerTranslator)
        self.mock_engine.get_languages.return_value = [
            {"code": "en", "name": "English", "native_name": "English"},
            {"code": "hi", "name": "Hindi", "native_name": "हिन्दी"},
            {"code": "mr", "name": "Marathi", "native_name": "मराठी"},
        ]
        self.mock_engine.get_status.return_value = {
            "status": "ready",
            "model_name": "facebook/nllb-200-distilled-600M",
            "device": "cpu",
            "quantized": True,
            "error": None,
            "languages": self.mock_engine.get_languages.return_value,
        }
        self.mock_engine.translate.return_value = TranslationResult(
            translated_text="नमस्ते",
            source_lang="en",
            target_lang="hi",
            model_name="facebook/nllb-200-distilled-600M",
            device="cpu",
            quantized=True,
            elapsed_ms=123.4,
        )
        app = create_app(translator_instance=self.mock_engine, preload_on_startup=False)
        self.client = TestClient(app)

    def test_index_contains_dropdowns_and_languages(self) -> None:
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn('id="sourceLang"', res.text)
        self.assertIn('id="targetLang"', res.text)
        self.assertIn("English", res.text)
        self.assertIn("Hindi", res.text)
        self.assertIn("Marathi", res.text)

    def test_languages_endpoint(self) -> None:
        res = self.client.get("/api/languages")
        self.assertEqual(res.status_code, 200)
        codes = [item["code"] for item in res.json()["languages"]]
        self.assertEqual(codes, ["en", "hi", "mr"])

    def test_health_endpoint(self) -> None:
        res = self.client.get("/api/health")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["status"], "ready")

    def test_translate_endpoint_success(self) -> None:
        res = self.client.post(
            "/api/translate",
            json={"text": "Hello", "source_lang": "en", "target_lang": "hi"},
        )
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["translated_text"], "नमस्ते")
        self.assertEqual(body["source_lang"], "en")
        self.assertEqual(body["target_lang"], "hi")

    def test_translate_endpoint_invalid_language(self) -> None:
        res = self.client.post(
            "/api/translate",
            json={"text": "Hello", "source_lang": "es", "target_lang": "hi"},
        )
        self.assertEqual(res.status_code, 400)

    def test_translate_endpoint_blank_text(self) -> None:
        res = self.client.post(
            "/api/translate",
            json={"text": "   ", "source_lang": "en", "target_lang": "hi"},
        )
        self.assertEqual(res.status_code, 400)


if __name__ == "__main__":
    unittest.main()
