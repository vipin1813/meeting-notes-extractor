import json
import os
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field
from openai import OpenAI

DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

class ActionItem(BaseModel):
    title: str = Field(..., description="Short actionable task title")
    owner: str = Field("", description="Person responsible")
    due_date: str = Field("", description="Due date in ISO-8601 if known, else empty")
    priority: str = Field("normal", description="low|normal|high|critical")
    status: str = Field("open", description="open|blocked|in_progress|done")
    context: str = Field("", description="Any extra detail needed to act")

class MeetingNotes(BaseModel):
    meeting_title: str
    meeting_datetime: str
    attendees: List[str]
    agenda: List[str]
    key_points: List[str]
    decisions: List[str]
    risks_or_blockers: List[str]
    summary: str
    action_items: List[ActionItem]

SYSTEM_INSTRUCTIONS = """You are a meticulous meeting notes generator.
Extract clean, structured notes and crisp action items from transcripts.
Only include facts present in the transcript; do not invent names, dates, or tasks.
Prefer bullet points. Keep titles short and clear."""

USER_SCHEMA_REQUEST = """From the transcript below, return a STRICT JSON matching this schema:

{
  "meeting_title": "string",
  "meeting_datetime": "string",  // If not present, set to ""
  "attendees": ["string", ...],
  "agenda": ["string", ...],
  "key_points": ["string", ...],
  "decisions": ["string", ...],
  "risks_or_blockers": ["string", ...],
  "summary": "string",
  "action_items": [
    {
      "title": "string",
      "owner": "string",
      "due_date": "string",
      "priority": "low|normal|high|critical",
      "status": "open|blocked|in_progress|done",
      "context": "string"
    }
  ]
}

Rules:
- If something is unknown, use an empty string "" or empty array [].
- Action items must be concrete and actionable.
- Do not include any text outside the JSON object.
"""

def _client(api_key: Optional[str] = None) -> OpenAI:
    key = api_key or os.getenv("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY is not set.")
    return OpenAI(api_key=key)

def generate_structured_notes(
    transcript_text: str,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    temperature: float = 0.2,
) -> MeetingNotes:
    client = _client(api_key)
    model = model or DEFAULT_MODEL

    # We’ll strongly nudge JSON-only output
    resp = client.chat.completions.create(
        model=model,
        temperature=temperature,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_INSTRUCTIONS},
            {"role": "user", "content": USER_SCHEMA_REQUEST + "\n\n--- TRANSCRIPT START ---\n" + transcript_text + "\n--- TRANSCRIPT END ---"}
        ],
    )

    raw = resp.choices[0].message.content.strip()
    try:
        data = json.loads(raw)
    except Exception as e:
        # Fallback: try to repair JSON
        import re
        raw_clean = re.sub(r"```json|```", "", raw).strip()
        data = json.loads(raw_clean)

    # Validate & coerce with Pydantic
    notes = MeetingNotes(**data)
    return notes

def draft_markdown(notes: MeetingNotes) -> str:
    ai_rows = []
    for i, item in enumerate(notes.action_items, 1):
        ai_rows.append(f"- **{i}. {item.title}**  \n  Owner: {item.owner or '—'} | Due: {item.due_date or '—'} | Priority: {item.priority} | Status: {item.status}\n  \n  _Context:_ {item.context or '—'}")

    md = f"""# {notes.meeting_title or "Meeting Notes"}

**When:** {notes.meeting_datetime or "—"}  
**Attendees:** {", ".join(notes.attendees) if notes.attendees else "—"}

## Agenda
{chr(10).join(f"- {a}" for a in (notes.agenda or [])) or "—"}

## Key Points
{chr(10).join(f"- {kp}" for kp in (notes.key_points or [])) or "—"}

## Decisions
{chr(10).join(f"- {d}" for d in (notes.decisions or [])) or "—"}

## Risks / Blockers
{chr(10).join(f"- {r}" for r in (notes.risks_or_blockers or [])) or "—"}

## Summary
{notes.summary or "—"}

## Action Items
{chr(10).join(ai_rows) if ai_rows else "—"}
"""
    return md

