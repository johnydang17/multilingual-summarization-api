from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import pipeline

# Tworzymy instancję FastAPI z jawnie włączonymi docs
app = FastAPI(
    title="Multilingual Summarization API",
    description="API for multilingual text summarization",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json"
)

# Dane wejściowe
class TextInput(BaseModel):
    text: str
    max_length: int = 100
    min_length: int = 30

# Dane wyjściowe
class SummaryOutput(BaseModel):
    language: str
    summary: str

# Mały, szybki model do testów (działa na Render)
summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")

# Endpoint /summarize
@app.post("/summarize", response_model=SummaryOutput)
async def summarize_text(input_data: TextInput):
    text = input_data.text.strip()
    if len(text) < 20:
        raise HTTPException(status_code=400, detail="Text is too short for summarization.")
    try:
        summary_list = summarizer(
            text,
            max_length=input_data.max_length,
            min_length=input_data.min_length,
            do_sample=False
        )
        summary_text = summary_list[0]["summary_text"]
        return {"language": "en", "summary": summary_text}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
