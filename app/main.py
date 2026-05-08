from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routers import sentiment, health
from contextlib import asynccontextmanager
from app.services.model_service import model_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_service.load_or_train()
    yield


app = FastAPI(
    title="Sentiment Analyzer API",
    description="Analyze text sentiment using ML — supports single text, batch, and CSV upload",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router, tags=["Health"])
app.include_router(sentiment.router, prefix="/api/sentiment", tags=["Sentiment"])
