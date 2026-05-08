from fastapi import APIRouter, UploadFile, File, HTTPException
from app.schemas.sentiment import TextRequest, BatchRequest, SentimentResult, BatchResult, ModelInfo
from app.services.model_service import model_service
import pandas as pd
import io

router = APIRouter()


@router.post("/analyze", response_model=SentimentResult)
def analyze(request: TextRequest):
    """Analyze sentiment of a single text."""
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    return model_service.predict(request.text)


@router.post("/batch", response_model=BatchResult)
def batch_analyze(request: BatchRequest):
    """Analyze sentiment of multiple texts at once."""
    if not request.texts:
        raise HTTPException(status_code=400, detail="Texts list cannot be empty")
    if len(request.texts) > 100:
        raise HTTPException(status_code=400, detail="Maximum 100 texts per batch")

    results = model_service.predict_batch(request.texts)
    sentiments = [r["sentiment"] for r in results]

    return BatchResult(
        results=results,
        total=len(results),
        positive_count=sentiments.count("positive"),
        negative_count=sentiments.count("negative"),
        neutral_count=sentiments.count("neutral"),
    )


@router.post("/csv", response_model=BatchResult)
async def analyze_csv(file: UploadFile = File(...), text_column: str = "text"):
    """Upload a CSV file and analyze sentiment for a text column."""
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are supported")

    content = await file.read()
    try:
        df = pd.read_csv(io.StringIO(content.decode("utf-8")))
    except Exception:
        raise HTTPException(status_code=400, detail="Could not parse CSV file")

    if text_column not in df.columns:
        raise HTTPException(
            status_code=400,
            detail=f"Column '{text_column}' not found. Available: {list(df.columns)}"
        )

    texts = df[text_column].dropna().astype(str).tolist()
    if len(texts) > 500:
        raise HTTPException(status_code=400, detail="Maximum 500 rows per CSV")

    results = model_service.predict_batch(texts)
    sentiments = [r["sentiment"] for r in results]

    return BatchResult(
        results=results,
        total=len(results),
        positive_count=sentiments.count("positive"),
        negative_count=sentiments.count("negative"),
        neutral_count=sentiments.count("neutral"),
    )


@router.get("/model-info", response_model=ModelInfo)
def model_info():
    """Get information about the current ML model."""
    return model_service.get_info()
