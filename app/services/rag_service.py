import asyncio
import logging
from typing import AsyncGenerator
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import text
from app.core.config import get_settings

settings = get_settings()
logger = logging.getLogger(__name__)


class RAGService:

    def __init__(self):
        self._embedding_model = None

    def _get_embedding_model(self):
        if self._embedding_model is None:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Loading embedding model: {settings.EMBEDDING_MODEL}")
            self._embedding_model = SentenceTransformer(settings.EMBEDDING_MODEL)
        return self._embedding_model

    def embed_text(self, text_input: str) -> list[float]:
        model = self._get_embedding_model()
        embedding = model.encode(text_input, convert_to_numpy=True)
        return embedding.tolist()

    async def search_similar_chunks(
        self,
        question: str,
        document_id: int,
        db: AsyncSession,
        top_k: int = 8,             # FIX: increased from 5 → 8
        min_similarity: float = 0.2, # FIX: lowered from 0.3 → 0.2
    ) -> list[dict]:
        """
        Find the most semantically relevant chunks for a question.

        top_k=8: retrieve more candidates before filtering
        min_similarity=0.2: less aggressive filtering for short documents.
        0.3 was too strict — borderline relevant chunks (like a resume header)
        were being discarded even though they contained the answer.
        """
        question_vector = self.embed_text(question)

        query = text("""
            SELECT
                chunk_index,
                content,
                1 - (embedding <=> CAST(:query_vec AS vector)) AS similarity_score
            FROM document_chunks
            WHERE document_id = :doc_id
            ORDER BY embedding <=> CAST(:query_vec AS vector)
            LIMIT :top_k
        """)

        result = await db.execute(query, {
            "query_vec": str(question_vector),
            "doc_id": document_id,
            "top_k": top_k,
        })
        rows = result.fetchall()

        return [
            {
                "chunk_index": row.chunk_index,
                "content": row.content,
                "similarity_score": float(row.similarity_score),
            }
            for row in rows
            if float(row.similarity_score) >= min_similarity
        ]

    def build_prompt(self, question: str, chunks: list[dict]) -> str:
        """
        Build the LLM prompt.

        KEY FIX: Changed from "only answer if literally found"
        to "use reasoning and inference from context".

        The old prompt caused false negatives:
        - Question: "whose resume is this"
        - Context has: "Himanshi Dwivedi" at the top
        - Old LLM said: "not found" (word 'resume' not in context)
        - New LLM says: "This is Himanshi Dwivedi's resume" (inferred)
        """
        if not chunks:
            return (
                f"You are a helpful assistant.\n"
                f"The user asked: {question}\n"
                f"No relevant content was found in the document. "
                f"Tell the user you couldn't find that information."
            )

        context_parts = []
        for i, chunk in enumerate(chunks, 1):
            score = chunk["similarity_score"]
            context_parts.append(
                f"[Excerpt {i} — relevance: {score:.2f}]\n{chunk['content']}"
            )
        context = "\n\n---\n\n".join(context_parts)

        return f"""You are a helpful document assistant. Answer the user's question based on the context provided below.

INSTRUCTIONS:
- Use reasoning and inference — if the answer can be logically derived from the context, provide it
- If context shows a person's name at the top of a CV/resume, you can infer the document belongs to that person
- If context shows a company name under "WORK EXPERIENCE", you can infer that's where the person worked
- Only say "I couldn't find that information" if the context truly has NO relevant information whatsoever
- Be concise and direct in your answer

CONTEXT FROM DOCUMENT:
{context}

USER QUESTION: {question}

ANSWER:"""

    async def stream_answer(
        self,
        question: str,
        document_id: int,
        db: AsyncSession,
    ) -> AsyncGenerator[str, None]:
        chunks = await self.search_similar_chunks(question, document_id, db)

        if not chunks:
            yield "I couldn't find relevant information in this document for your question."
            return

        prompt = self.build_prompt(question, chunks)

        if settings.USE_OPENAI and settings.OPENAI_API_KEY:
            async for token in self._stream_openai(prompt):
                yield token
        else:
            async for token in self._stream_ollama(prompt):
                yield token

    async def _stream_ollama(self, prompt: str) -> AsyncGenerator[str, None]:
        import ollama

        try:
            loop = asyncio.get_event_loop()

            def _sync_call():
                return ollama.chat(
                    model=settings.OLLAMA_MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    stream=True,
                )

            stream = await loop.run_in_executor(None, _sync_call)

            for chunk in stream:
                token = chunk.get("message", {}).get("content", "")
                if token:
                    yield token

        except Exception as e:
            error_msg = str(e)
            logger.error(f"Ollama streaming error: {error_msg}")
            if "connection" in error_msg.lower() or "refused" in error_msg.lower():
                yield "\n\n[Error: Ollama is not running. Run: ollama serve]"
            else:
                yield f"\n\n[Error: {error_msg}]"

    async def _stream_openai(self, prompt: str) -> AsyncGenerator[str, None]:
        from openai import AsyncOpenAI
        client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)
        stream = await client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": prompt}],
            stream=True,
        )
        async for chunk in stream:
            token = chunk.choices[0].delta.content or ""
            if token:
                yield token

    async def get_document_chunks_count(
        self,
        document_id: int,
        db: AsyncSession,
    ) -> int:
        result = await db.execute(
            text("SELECT COUNT(*) FROM document_chunks WHERE document_id = :doc_id"),
            {"doc_id": document_id},
        )
        return result.scalar() or 0


rag_service = RAGService()