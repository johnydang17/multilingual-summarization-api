from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import pipeline
from langdetect import detect
from typing import Dict

app = FastAPI(
    title="Multilingual Summarization API",
    description="API for multilingual text summarization",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json"
)


# Lazy loading models - don't load all at startup
model_names = {
    "en": "facebook/bart-large-cnn",
    "pl": "mrm8488/bert2bert_shared-pl-en",
    "es": "mrm8488/bert2bert_shared-pl-en"  # example: same model for Spanish
}
models: Dict[str, pipeline] = {}


class TextInput(BaseModel):
    text: str
    max_length: int = 100
    min_length: int = 30


def get_summarizer(lang: str):
    if lang not in model_names:
        raise HTTPException(status_code=400, detail=f"Language '{lang}' is not supported yet.")
    if lang not in models:
        try:
            models[lang] = pipeline("summarization", model=model_names[lang])
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Error loading model for language {lang}: {str(e)}")
    return models[lang]


@app.post("/summarize")
async def summarize_text(input_data: TextInput):
    text = input_data.text.strip()

    if len(text) < 20:
        raise HTTPException(status_code=400, detail="Text is too short for summarization.")

    try:
        lang = detect(text)
    except Exception:
        raise HTTPException(status_code=400, detail="Unable to detect the language of the text.")

    summarizer = get_summarizer(lang)

    try:
        summary_list = summarizer(
            text,
            max_length=input_data.max_length,
            min_length=input_data.min_length,
            do_sample=False
        )
        summary_text = summary_list[0].get("summary_text", "")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error during summarization: {str(e)}")

    return {
        "language": lang,
        "summary": summary_text
    }
