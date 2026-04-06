import os
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import pipeline
import torch
from langchain_groq import ChatGroq
from typing import Tuple, List, Dict

# -----------------------------
# Load Environment Variables
# -----------------------------
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is not set in environment variables")

# -----------------------------
# Configuration
# -----------------------------
DEVICE = 0 if torch.cuda.is_available() else -1

INTENT_LABELS = [
    "login_issue",
    "payment_issue",
    "bug_report",
    "feature_request",
    "general_query",
    "complaint"
]

# -----------------------------
# App Initialization
# -----------------------------
app = FastAPI(
    title="Emotion + Intent Conversational AI",
    version="3.0.0"
)

# -----------------------------
# Global Models
# -----------------------------
intent_classifier = None
emotion_classifier = None
llm = None

# -----------------------------
# Startup Event
# -----------------------------


@app.on_event("startup")
def load_models():
    global intent_classifier, emotion_classifier, llm

    try:
        intent_classifier = pipeline(
            "zero-shot-classification",
            model="facebook/bart-large-mnli",
            device=DEVICE
        )

        emotion_classifier = pipeline(
            "text-classification",
            model="j-hartmann/emotion-english-distilroberta-base",
            device=DEVICE
        )

        llm = ChatGroq(
            model="llama-3.3-70b-versatile",
            api_key=GROQ_API_KEY
        )

        print("✅ Models loaded successfully")

    except Exception as e:
        raise RuntimeError(f"❌ Model loading failed: {e}")

# -----------------------------
# Request Schema
# -----------------------------


class ChatRequest(BaseModel):
    message: str
    history: List[Dict[str, str]] = []

# -----------------------------
# Core Functions
# -----------------------------


def detect_intent(text: str) -> Tuple[str, float]:
    if intent_classifier is None:
        raise RuntimeError("Intent model not loaded")

    result = intent_classifier(text, INTENT_LABELS)
    return result["labels"][0], float(result["scores"][0])


def detect_emotion(text: str) -> Tuple[str, float]:
    if emotion_classifier is None:
        raise RuntimeError("Emotion model not loaded")

    result = emotion_classifier(text)
    return result[0]["label"], float(result[0]["score"])


def build_conversation(history: List[Dict[str, str]]) -> str:
    """Convert chat history into prompt format"""
    conversation = ""
    for msg in history[-6:]:  # limit memory
        role = msg.get("role", "user")
        content = msg.get("content", "")
        conversation += f"{role}: {content}\n"
    return conversation


def generate_response(
    message: str,
    intent: str,
    emotion: str,
    history: List[Dict[str, str]]
) -> str:
    if llm is None:
        raise RuntimeError("LLM not initialized")

    conversation = build_conversation(history)

    prompt = f"""
You are a helpful and empathetic AI assistant.

Conversation so far:
{conversation}

User message: "{message}"
Detected intent: {intent}
Detected emotion: {emotion}

Respond naturally, contextually, and helpfully.
"""

    try:
        response = llm.invoke(prompt)
        return response.content.strip()

    except Exception as e:
        raise RuntimeError(f"LLM generation failed: {e}")

# -----------------------------
# API Endpoint
# -----------------------------


@app.post("/chat")
def chat(req: ChatRequest):
    message = req.message.strip()

    if not message:
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    try:
        # Step 1: Detect intent & emotion
        intent, intent_score = detect_intent(message)
        emotion, emotion_score = detect_emotion(message)

        # Step 2: Generate response with memory
        response = generate_response(
            message,
            intent,
            emotion,
            req.history
        )

        return {
            "input": message,
            "intent": {
                "label": intent,
                "confidence": intent_score
            },
            "emotion": {
                "label": emotion,
                "confidence": emotion_score
            },
            "response": response
        }

    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Unexpected server error"
        )
