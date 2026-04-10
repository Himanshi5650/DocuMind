import json
import logging
from fastapi import APIRouter, WebSocket, WebSocketDisconnect, Depends, HTTPException, Query, status
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.core.config import get_settings
from app.core.database import get_db
from app.core.security import decode_access_token, get_current_user
from app.models.user import User
from app.models.document import Document, DocumentStatus
from app.services.rag_service import rag_service

router = APIRouter(prefix="/chat", tags=["Chat"])
settings = get_settings()
logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════
# REST endpoint — /ask
# ══════════════════════════════════════════════════════════

class AskRequest(BaseModel):
    """Request body for the REST chat endpoint."""
    document_id: int
    question: str


class AskResponse(BaseModel):
    """Response from the REST chat endpoint."""
    answer: str
    document_id: int
    question: str
    chunks_found: int


@router.post(
    "/ask",
    response_model=AskResponse,
    summary="Ask a question about a document (REST — use this in Swagger)",
)
async def ask_question(
    payload: AskRequest,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    Ask a question about an uploaded document and get a complete answer.

    This is the REST alternative to the WebSocket /chat endpoint.
    Use this endpoint in Swagger UI for easy testing.
    Use WebSocket /chat in production for real-time streaming.

    The document must have status = "completed" before querying.
    Upload first → wait for completed → then ask questions.

    How it works (RAG pipeline):
    1. Your question is converted to a 384-dim embedding vector
    2. pgvector finds the 5 most semantically similar chunks
    3. Those chunks are passed to Mistral as context
    4. Mistral answers using ONLY that context (no hallucination)
    5. Complete answer returned in one response
    """
    if not payload.question.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question cannot be empty",
        )

    if len(payload.question) > 1000:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question too long. Maximum 1000 characters.",
        )

    # Verify document exists and belongs to this user
    doc_result = await db.execute(
        select(Document).where(
            Document.id == payload.document_id,
            Document.owner_id == current_user.id,
        )
    )
    document = doc_result.scalar_one_or_none()

    if not document:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document {payload.document_id} not found",
        )

    if document.status != DocumentStatus.COMPLETED:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Document is '{document.status}'. Wait for status = 'completed' before querying.",
        )

    # Retrieve relevant chunks
    chunks = await rag_service.search_similar_chunks(
        question=payload.question,
        document_id=payload.document_id,
        db=db,
    )

    if not chunks:
        return AskResponse(
            answer="I couldn't find relevant information in this document for your question.",
            document_id=payload.document_id,
            question=payload.question,
            chunks_found=0,
        )

    # Build prompt and get full answer (no streaming for REST)
    prompt = rag_service.build_prompt(payload.question, chunks)

    try:
        import ollama
        response = ollama.chat(
            model=settings.OLLAMA_MODEL,
            messages=[{"role": "user", "content": prompt}],
            stream=False,
        )
        answer = response["message"]["content"].strip()
    except Exception as e:
        error_msg = str(e)
        if "connection" in error_msg.lower() or "refused" in error_msg.lower():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Ollama is not running. Start it with: ollama serve",
            )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"LLM error: {error_msg}",
        )

    return AskResponse(
        answer=answer,
        document_id=payload.document_id,
        question=payload.question,
        chunks_found=len(chunks),
    )


# ══════════════════════════════════════════════════════════
# WebSocket endpoint — /chat (streaming)
# ══════════════════════════════════════════════════════════

@router.websocket("")
async def chat_websocket(
    websocket: WebSocket,
    token: str = Query(..., description="JWT token for authentication"),
    db: AsyncSession = Depends(get_db),
):
    """
    WebSocket endpoint for real-time streaming AI document chat.

    WHY WebSocket instead of REST here?
    Mistral takes 10-15 seconds to generate a full answer.
    WebSocket sends each token as it's generated — user sees
    the answer being "typed" in real time, like ChatGPT.

    Connect: ws://localhost:8000/api/v1/chat?token=YOUR_JWT_TOKEN

    Send:    {"document_id": 1, "question": "What is the due date?"}

    Receive: tokens streamed as plain text, then:
             {"type": "done", "document_id": 1, "question": "..."}

    On error: {"type": "error", "message": "..."}
    """

    # ── Auth via query param ───────────────────────────────
    # WebSocket connections cannot send Authorization headers.
    # JWT is passed as ?token= query parameter instead.
    payload = decode_access_token(token)
    if not payload:
        await websocket.close(code=4001, reason="Invalid or expired token")
        return

    user_id = payload.get("sub")
    if not user_id:
        await websocket.close(code=4001, reason="Invalid token payload")
        return

    result = await db.execute(select(User).where(User.id == int(user_id)))
    current_user = result.scalar_one_or_none()

    if not current_user or not current_user.is_active:
        await websocket.close(code=4001, reason="User not found or inactive")
        return

    await websocket.accept()
    await websocket.send_text(json.dumps({
        "type": "connected",
        "message": "Connected. Ready to answer questions.",
    }))

    # ── Message loop ───────────────────────────────────────
    try:
        while True:
            raw_message = await websocket.receive_text()

            try:
                message = json.loads(raw_message)
                document_id = message.get("document_id")
                question = message.get("question", "").strip()
            except json.JSONDecodeError:
                await websocket.send_text(json.dumps({
                    "type": "error",
                    "message": "Invalid JSON. Send: {\"document_id\": 1, \"question\": \"...\"}",
                }))
                continue

            if not document_id:
                await websocket.send_text(json.dumps({
                    "type": "error", "message": "document_id is required",
                }))
                continue

            if not question:
                await websocket.send_text(json.dumps({
                    "type": "error", "message": "question cannot be empty",
                }))
                continue

            if len(question) > 1000:
                await websocket.send_text(json.dumps({
                    "type": "error", "message": "Question too long. Max 1000 characters.",
                }))
                continue

            # Verify document ownership + status
            doc_result = await db.execute(
                select(Document).where(
                    Document.id == document_id,
                    Document.owner_id == current_user.id,
                )
            )
            document = doc_result.scalar_one_or_none()

            if not document:
                await websocket.send_text(json.dumps({
                    "type": "error",
                    "message": f"Document {document_id} not found",
                }))
                continue

            if document.status != DocumentStatus.COMPLETED:
                await websocket.send_text(json.dumps({
                    "type": "error",
                    "message": f"Document is '{document.status}'. Wait for 'completed'.",
                }))
                continue

            # Start RAG pipeline
            await websocket.send_text(json.dumps({
                "type": "start",
                "message": "Searching document and generating answer...",
            }))

            try:
                async for token in rag_service.stream_answer(
                    question=question,
                    document_id=document_id,
                    db=db,
                ):
                    await websocket.send_text(token)

                await websocket.send_text(json.dumps({
                    "type": "done",
                    "document_id": document_id,
                    "question": question,
                }))

            except Exception as e:
                logger.error(f"RAG pipeline error: {e}")
                await websocket.send_text(json.dumps({
                    "type": "error",
                    "message": f"Error generating answer: {str(e)}",
                }))

    except WebSocketDisconnect:
        logger.info(f"WebSocket disconnected (user_id={user_id})")

    except Exception as e:
        logger.error(f"Unexpected WebSocket error: {e}")
        try:
            await websocket.send_text(json.dumps({
                "type": "error", "message": f"Unexpected error: {str(e)}",
            }))
            await websocket.close(code=1011)
        except Exception:
            pass
