import json
from typing import Dict, Any, List

from .llm import MeetingNotes, ActionItem

def notes_to_json(notes: MeetingNotes) -> str:
    return notes.model_dump_json(indent=2)

def action_items_to_csv_rows(notes: MeetingNotes) -> List[List[str]]:
    rows = [["Title", "Owner", "Due Date", "Priority", "Status", "Context"]]
    for ai in notes.action_items:
        rows.append([ai.title, ai.owner, ai.due_date, ai.priority, ai.status, ai.context])
    return rows

def save_text(filepath: str, content: str) -> str:
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(content)
    return filepath

def save_json(filepath: str, data: Dict[str, Any]) -> str:
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return filepath

