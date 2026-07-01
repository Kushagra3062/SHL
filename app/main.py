"""
FastAPI application entry point — Milestone 3.

Exposes:
- GET /health
- POST /chat

Error handling: On any internal error, returns a safe minimal ChatResponse
instead of a 500, since a crashed call fails the harness's turn outright.
"""

import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.schemas import ChatRequest, ChatResponse, Recommendation
from app.retrieval import get_index
from app.agent import process_turn

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("main")

# ---------- Lifespan ----------
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load retrieval index on startup (synchronous, before accepting traffic)
    logger.info("Starting up and loading retrieval index...")
    idx = get_index()
    idx.load()
    logger.info("Index loaded. Ready to accept traffic.")
    yield
    logger.info("Shutting down...")

# ---------- App Init ----------
app = FastAPI(
    title="SHL Assessment Recommender Service",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------- Endpoints ----------

@app.get("/health", tags=["Health"])
async def health():
    """Service health check — responds instantly."""
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse, tags=["Chat"])
async def chat(request: ChatRequest):
    """
    Stateless multi-turn recommendation chat endpoint.
    Receives message history, returns reply, recommendations list,
    and end_of_conversation boolean.
    """
    if not request.messages:
        raise HTTPException(status_code=400, detail="Message list cannot be empty.")
    
    try:
        response = process_turn(request.messages)
        return response
    except Exception as e:
        # Never let a 500 leak — return a safe minimal response
        logger.error(f"Error processing chat: {e}", exc_info=True)
        return ChatResponse(
            reply="I apologize, but I encountered a temporary issue processing your request. Could you please try again?",
            recommendations=[],
            end_of_conversation=False,
        )
