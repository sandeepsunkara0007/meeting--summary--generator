import json
import os
import threading
from pathlib import Path
from typing import Dict, List, Optional

from ..schemas import Meeting


class MeetingStore:
    """Tiny JSON-file persistence. Swap for SQLite/Postgres(pgvector) behind the same 3 methods."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._lock = threading.Lock()

    def _load(self) -> Dict[str, dict]:
        if not self.path.exists():
            return {}
        return json.loads(self.path.read_text(encoding="utf-8") or "{}")

    def save(self, meeting: Meeting) -> None:
        with self._lock:
            data = self._load()
            data[meeting.id] = meeting.model_dump(mode="json")
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
            os.replace(tmp, self.path)

    def get(self, meeting_id: str) -> Optional[Meeting]:
        d = self._load().get(meeting_id)
        return Meeting.model_validate(d) if d else None

    def list(self) -> List[Meeting]:
        ms = [Meeting.model_validate(d) for d in self._load().values()]
        return sorted(ms, key=lambda m: (m.date or m.created_at.date(), m.created_at))
