"""
CosmosIQ backend -- main FastAPI application.

Wires together: intent routing, hybrid RAG retrieval, the orbital mechanics
tool service, NASA APOD integration, and the fine-tuned model's inference
endpoint (hosted separately on HF Spaces).
"""
import logging

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.config import settings, validate_settings
from app import retrieval, inference_client, nasa_service, tool_service
from app.intent_router import classify_intent, INTENT_TOOL, INTENT_NASA, INTENT_RAG, INTENT_GENERAL

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("cosmosiq-backend")

app = FastAPI(title="CosmosIQ Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_startup_error = None


@app.on_event("startup")
def startup():
    global _startup_error
    missing = validate_settings()
    if missing:
        _startup_error = "Missing required settings: " + ", ".join(missing)
        logger.error(_startup_error)
        return

    try:
        retrieval.load_retrieval_components()
    except Exception as e:
        _startup_error = "Failed to load retrieval components: " + str(e)
        logger.exception(_startup_error)


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    response: str
    intent: str
    sources: list = []
    extra: dict = {}


@app.get("/")
def root():
    return {"status": "CosmosIQ backend running", "startup_error": _startup_error}


@app.get("/health")
def health():
    if _startup_error:
        return {"status": "unhealthy", "error": _startup_error}

    retrieval_ready = retrieval.is_ready()
    inference_health = inference_client.check_health()

    return {
        "status": "healthy" if retrieval_ready else "degraded",
        "retrieval_ready": retrieval_ready,
        "inference_server": inference_health,
    }


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    if _startup_error:
        raise HTTPException(status_code=503, detail=_startup_error)

    intent = classify_intent(req.message)
    logger.info("Query classified as: " + intent + " | message: " + req.message[:80])

    if intent == INTENT_TOOL:
        return _handle_tool(req.message)
    elif intent == INTENT_NASA:
        return _handle_nasa(req.message)
    elif intent == INTENT_GENERAL:
        return _handle_general(req.message)
    else:
        return _handle_rag(req.message)


def _handle_tool(message):
    result = tool_service.calculate_orbital_period(message)
    if not result.get("success"):
        return ChatResponse(
            response=result.get("error", "Could not perform the calculation."),
            intent=INTENT_TOOL,
        )
    return ChatResponse(
        response=result["explanation"],
        intent=INTENT_TOOL,
        extra={
            "altitude_km": result["altitude_km"],
            "orbital_period_seconds": result["orbital_period_seconds"],
            "orbital_velocity_ms": result["orbital_velocity_ms"],
        },
    )


def _handle_nasa(message):
    apod_data = nasa_service.get_apod()
    response_text = nasa_service.format_apod_for_chat(apod_data)
    extra = {}
    if apod_data.get("success"):
        extra = {
            "media_type": apod_data["media_type"],
            "url": apod_data["url"],
            "hdurl": apod_data.get("hdurl"),
            "date": apod_data["date"],
        }
    return ChatResponse(response=response_text, intent=INTENT_NASA, extra=extra)


def _handle_general(message):
    message_lower = message.lower().strip()
    if any(message_lower.startswith(g) for g in ["hi", "hello", "hey"]):
        response = "Hi! I'm CosmosIQ, your space and astronomy research assistant. Ask me about astrophysics, orbital mechanics, or today's astronomy picture."
    elif any(message_lower.startswith(g) for g in ["thanks", "thank you"]):
        response = "You're welcome! Let me know if you have more questions."
    elif any(message_lower.startswith(g) for g in ["bye", "goodbye"]):
        response = "Goodbye! Come back anytime you have space-related questions."
    else:
        response = "Hello! How can I help with your space or astronomy question?"
    return ChatResponse(response=response, intent=INTENT_GENERAL)


def _handle_rag(message):
    if not retrieval.is_ready():
        raise HTTPException(status_code=503, detail="Retrieval system not ready.")

    retrieved_chunks = retrieval.hybrid_retrieve(message, k=3)

    if not retrieved_chunks:
        context_text = "No relevant documents found."
    else:
        context_parts = []
        for i, chunk in enumerate(retrieved_chunks):
            context_parts.append("[" + str(i + 1) + "] " + chunk["title"] + ": " + chunk["text"][:500])
        context_text = "\n\n".join(context_parts)

    prompt = (
        "Context from research papers:\n" + context_text + "\n\n"
        "Question: " + message + "\n\n"
        "Answer the question using the context above. Be concise."
    )

    gen_result = inference_client.generate(prompt, max_new_tokens=80)

    if not gen_result.get("success"):
        raise HTTPException(status_code=503, detail=gen_result.get("error", "Generation failed."))

    sources = []
    for c in retrieved_chunks:
        sources.append({"title": c["title"], "url": c["url"], "source": c["source"]})

    return ChatResponse(
        response=gen_result["text"],
        intent=INTENT_RAG,
        sources=sources,
        extra={"generation_time_seconds": gen_result.get("generation_time_seconds")},
    )
