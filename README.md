# FastAPI Sentiment Analyzer

REST API that analyzes text sentiment using a trained ML model (Logistic Regression + TF-IDF).

> Python 3.11 · FastAPI · scikit-learn · Pandas · pytest · Docker

## Features
- Single text sentiment analysis
- Batch analysis (up to 100 texts)
- CSV file upload (up to 500 rows)
- Auto-trains model on first run, saves to disk
- Swagger UI at `/docs`
- 6 pytest tests

## Quick start
```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```
API: http://localhost:8000 · Docs: http://localhost:8000/docs

## Or with Docker
```bash
docker-compose up --build
```

## Run tests
```bash
pytest tests/ -v
```

## Endpoints
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | /api/sentiment/analyze | Single text |
| POST | /api/sentiment/batch | Multiple texts |
| POST | /api/sentiment/csv | CSV file upload |
| GET | /api/sentiment/model-info | Model details |
| GET | /health | Health check |

## Example
```bash
curl -X POST http://localhost:8000/api/sentiment/analyze \
  -H "Content-Type: application/json" \
  -d '{"text": "I absolutely love this product!"}'

# Response:
# { "sentiment": "positive", "confidence": 0.94, "scores": {...} }
```

## License
MIT — Kenza Nabaghi
