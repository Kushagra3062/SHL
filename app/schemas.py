"""
Pydantic models for the API contract — Milestone 3.
These models are non-negotiable and match the grading schema exactly.
"""

from pydantic import BaseModel
from typing import Literal


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    messages: list[Message]


class Recommendation(BaseModel):
    name: str
    url: str
    test_type: str  # the derived test_type_code, e.g. "P" or "A,S"


class ChatResponse(BaseModel):
    reply: str
    recommendations: list[Recommendation]  # empty list when not committing
    end_of_conversation: bool
