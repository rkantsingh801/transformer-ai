"""FastAPI web application for the Neural Language Transformer."""

from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from translator import SUPPORTED_LANGUAGES, TransformerTranslator

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"


class TranslateRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000, description="Text to translate")
    source_lang: str = Field(..., description="Source language code (en, hi, mr)")
    target_lang: str = Field(..., description="Target language code (en, hi, mr)")


class TranslateResponse(BaseModel):
    translated_text: str
    source_lang: str
    target_lang: str
    model_name: str
    device: str
    quantized: bool
    elapsed_ms: float


def create_app(
    translator_instance: Optional[TransformerTranslator] = None,
    preload_on_startup: bool = True,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    engine = translator_instance or TransformerTranslator()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if preload_on_startup:
            engine.start_background_load()
        yield

    fastapi_app = FastAPI(
        title="AI Language Transformer",
        description="Neural Seq2Seq translation across English, Hindi, and Marathi.",
        version="1.0.0",
        lifespan=lifespan,
    )

    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    fastapi_app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @fastapi_app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @fastapi_app.get("/api/health")
    async def health():
        return engine.get_status()

    @fastapi_app.get("/api/languages")
    async def languages():
        return {"languages": engine.get_languages()}

    @fastapi_app.post("/api/translate", response_model=TranslateResponse)
    async def translate(payload: TranslateRequest):
        if payload.source_lang not in SUPPORTED_LANGUAGES:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported source language '{payload.source_lang}'.",
            )
        if payload.target_lang not in SUPPORTED_LANGUAGES:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported target language '{payload.target_lang}'.",
            )
        if not payload.text.strip():
            raise HTTPException(status_code=400, detail="Text to translate cannot be empty.")

        try:
            result = await asyncio.to_thread(
                engine.translate,
                text=payload.text,
                source_lang=payload.source_lang,
                target_lang=payload.target_lang,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Translation failed: {exc}") from exc

        return TranslateResponse(
            translated_text=result.translated_text,
            source_lang=result.source_lang,
            target_lang=result.target_lang,
            model_name=result.model_name,
            device=result.device,
            quantized=result.quantized,
            elapsed_ms=result.elapsed_ms,
        )

    return fastapi_app


app = create_app(
    preload_on_startup=os.getenv("TRANSLATOR_PRELOAD", "1").lower() in {"1", "true", "yes"}
)


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("TRANSLATOR_HOST", "127.0.0.1")
    port = int(os.getenv("TRANSLATOR_PORT", "8000"))
    uvicorn.run("app:app", host=host, port=port, reload=False)
