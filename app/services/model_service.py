import os
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from typing import List, Dict

MODEL_PATH = "model.joblib"

TRAINING_DATA = [
    ("I love this product, it's amazing!", "positive"),
    ("Best purchase I've ever made!", "positive"),
    ("Absolutely wonderful experience", "positive"),
    ("Great quality and fast delivery", "positive"),
    ("Highly recommend to everyone", "positive"),
    ("Excellent service, very happy", "positive"),
    ("This is terrible, complete waste of money", "negative"),
    ("Worst product ever, very disappointed", "negative"),
    ("Broken on arrival, awful quality", "negative"),
    ("Do not buy this, total scam", "negative"),
    ("Horrible experience, never again", "negative"),
    ("Very bad, not as described", "negative"),
    ("It's okay, nothing special", "neutral"),
    ("Average product, does the job", "neutral"),
    ("Not bad, not great either", "neutral"),
    ("Decent for the price", "neutral"),
    ("Meets expectations, nothing more", "neutral"),
    ("Standard quality, works fine", "neutral"),
    ("I'm so happy with this!", "positive"),
    ("Fantastic! Exceeded expectations", "positive"),
    ("Disgusting quality, very angry", "negative"),
    ("Complete disappointment", "negative"),
    ("Meh, it's fine I guess", "neutral"),
    ("Neither good nor bad", "neutral"),
]


class ModelService:
    def __init__(self):
        self.pipeline: Pipeline | None = None
        self.accuracy: float | None = None
        self.labels = ["positive", "negative", "neutral"]

    def load_or_train(self):
        if os.path.exists(MODEL_PATH):
            self.pipeline = joblib.load(MODEL_PATH)
            print("✅ Model loaded from disk")
        else:
            self.train()

    def train(self):
        texts = [d[0] for d in TRAINING_DATA]
        labels = [d[1] for d in TRAINING_DATA]

        X_train, X_test, y_train, y_test = train_test_split(
            texts, labels, test_size=0.2, random_state=42
        )

        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000)),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ])

        self.pipeline.fit(X_train, y_train)
        preds = self.pipeline.predict(X_test)
        self.accuracy = accuracy_score(y_test, preds)

        joblib.dump(self.pipeline, MODEL_PATH)
        print(f"✅ Model trained — accuracy: {self.accuracy:.2f}")

    def predict(self, text: str) -> Dict:
        if not self.pipeline:
            raise RuntimeError("Model not loaded")

        sentiment = self.pipeline.predict([text])[0]
        probs = self.pipeline.predict_proba([text])[0]
        classes = self.pipeline.classes_

        scores = {cls: round(float(prob), 4) for cls, prob in zip(classes, probs)}
        confidence = round(float(max(probs)), 4)

        return {
            "text": text,
            "sentiment": sentiment,
            "confidence": confidence,
            "scores": scores,
        }

    def predict_batch(self, texts: List[str]) -> List[Dict]:
        return [self.predict(t) for t in texts]

    def get_info(self) -> Dict:
        return {
            "model_type": "Logistic Regression + TF-IDF",
            "accuracy": self.accuracy,
            "trained_on": len(TRAINING_DATA),
            "labels": self.labels,
        }


model_service = ModelService()
