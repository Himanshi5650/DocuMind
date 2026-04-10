import json
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from typing import Any
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_db
from app.core.security import get_current_user
from app.core.config import get_settings
from app.models.user import User

router = APIRouter(prefix="/extract", tags=["Extraction"])
settings = get_settings()


# ── Request Schema ─────────────────────────────────────────

class ExtractionRequest(BaseModel):
    """
    Request body for structured data extraction.

    text: the raw unstructured text to extract from
    schema: dict defining what fields you want extracted
            Keys = field names, Values = description of what to extract

    Example:
    {
        "text": "John called Monday re: refund of Rs 2400 for order #1234",
        "schema": {
            "person_name": "The name of the person who called",
            "amount": "The monetary amount mentioned",
            "topic": "What the call was about",
            "order_id": "The order reference number"
        }
    }
    """
    text: str
    schema: dict[str, str]   # field_name → description of what to extract


class ExtractionResponse(BaseModel):
    """Response with extracted structured data."""
    extracted_data: dict[str, Any]
    fields_found: int
    fields_requested: int
    success: bool = True


# ── Route ──────────────────────────────────────────────────

@router.post(
    "",
    response_model=ExtractionResponse,
    summary="Extract structured data from unstructured text"
)
async def extract_structured_data(
    payload: ExtractionRequest,
    current_user: User = Depends(get_current_user),
):
    """
    Extract structured fields from any unstructured text.

    How it works:
    1. Build a prompt describing EXACTLY what fields to extract
    2. Tell the LLM to respond in JSON only
    3. Parse the JSON response
    4. Return clean structured data

    This is useful for:
    - Extracting data from emails → structured records
    - Parsing call notes → CRM fields
    - Processing invoices → line items
    - Any "messy text → clean JSON" transformation

    The schema dict tells the LLM what to look for:
    {
        "invoice_number": "The invoice or reference number",
        "total_amount": "The total amount due",
        "due_date": "When payment is due",
        "vendor_name": "Who issued the invoice"
    }
    """

    # Validate inputs
    if not payload.text.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Text cannot be empty"
        )

    if not payload.schema:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Schema cannot be empty — provide at least one field to extract"
        )

    if len(payload.text) > 10000:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Text too long. Maximum 10,000 characters."
        )

    # Run extraction
    try:
        extracted = await _extract_with_llm(payload.text, payload.schema)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Extraction failed: {str(e)}"
        )

    return ExtractionResponse(
        extracted_data=extracted,
        fields_found=len([v for v in extracted.values() if v is not None]),
        fields_requested=len(payload.schema),
    )


async def _extract_with_llm(text: str, schema: dict[str, str]) -> dict:
    """
    Use the LLM to extract structured data from text.

    The prompt engineering here is critical:
    1. List every field the LLM should find
    2. Instruct it to return ONLY valid JSON — no extra text
    3. Instruct it to use null for missing fields
    4. Parse and return the JSON

    Why "return ONLY valid JSON"?
    LLMs naturally add explanations like "Here is the extracted data:..."
    We don't want that — we want clean JSON we can parse programmatically.
    The instruction "DO NOT include any explanation" suppresses this.
    """

    # Build the fields description for the prompt
    fields_description = "\n".join([
        f'  - "{field}": {description}'
        for field, description in schema.items()
    ])

    # Build example output structure
    example_output = json.dumps(
        {field: f"<extracted {field}>" for field in schema.keys()},
        indent=2
    )

    prompt = f"""You are a data extraction assistant. Extract specific information from the text below.

FIELDS TO EXTRACT:
{fields_description}

RULES:
1. Return ONLY a valid JSON object — no explanation, no markdown, no extra text
2. Use null for any field that cannot be found in the text
3. Extract values exactly as they appear in the text
4. Do not invent or guess values not present in the text

EXPECTED OUTPUT FORMAT:
{example_output}

TEXT TO EXTRACT FROM:
{text}

JSON OUTPUT:"""

    if settings.USE_OPENAI and settings.OPENAI_API_KEY:
        return await _call_openai(prompt, schema)
    else:
        return await _call_ollama(prompt, schema)


async def _call_ollama(prompt: str, schema: dict) -> dict:
    """
    Call Ollama (local Mistral) for extraction.
    Returns parsed dict or raises exception.
    """
    import ollama

    try:
        response = ollama.chat(
            model=settings.OLLAMA_MODEL,
            messages=[{"role": "user", "content": prompt}],
            stream=False,   # extraction needs complete response to parse JSON
        )

        raw_text = response["message"]["content"].strip()
        return _parse_json_response(raw_text, schema)

    except Exception as e:
        error_msg = str(e)
        if "connection" in error_msg.lower() or "refused" in error_msg.lower():
            raise Exception(
                "Ollama is not running. Start it with: ollama serve"
            )
        raise Exception(f"Ollama error: {error_msg}")


async def _call_openai(prompt: str, schema: dict) -> dict:
    """
    Call OpenAI GPT-4 for extraction (optional).
    Used when USE_OPENAI=True in .env
    """
    from openai import AsyncOpenAI

    client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)

    response = await client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {
                "role": "system",
                "content": "You are a data extraction assistant. Always respond with valid JSON only."
            },
            {"role": "user", "content": prompt}
        ],
        response_format={"type": "json_object"},  # forces JSON output
        stream=False,
    )

    raw_text = response.choices[0].message.content.strip()
    return _parse_json_response(raw_text, schema)


def _parse_json_response(raw_text: str, schema: dict) -> dict:
    """
    Parse the LLM's response into a clean dict.

    LLMs sometimes wrap JSON in markdown code blocks:
        ```json
        {"name": "John"}
        ```

    We strip those fences before parsing.

    If parsing fails entirely, return nulls for all fields
    rather than crashing — better to return empty data than error.
    """

    # Strip common markdown code fence patterns
    # LLMs often wrap JSON in ```json ... ``` even when told not to
    text = raw_text
    if text.startswith("```"):
        lines = text.split("\n")
        # Remove first line (```json or ```) and last line (```)
        text = "\n".join(lines[1:-1]) if len(lines) > 2 else text

    text = text.strip()

    try:
        parsed = json.loads(text)
        # Ensure all requested fields exist (with null if missing)
        result = {}
        for field in schema.keys():
            result[field] = parsed.get(field, None)
        return result

    except json.JSONDecodeError:
        # Return nulls for all fields if JSON parsing fails
        # This gives the client something to work with rather than crashing
        print(f"Warning: Could not parse LLM response as JSON: {raw_text[:200]}")
        return {field: None for field in schema.keys()}
