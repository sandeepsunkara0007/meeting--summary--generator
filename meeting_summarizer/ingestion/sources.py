"""Input layer. Everything downstream consumes `RawTranscript`, so audio plugs in without other changes:
AudioSource(path, transcriber) -> Transcriber.transcribe() -> text -> same pipeline."""
import datetime as dt
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

_HEADER_KEYS = {"meeting", "title", "date", "attendees", "participants", "agenda"}
_SPEAKER = re.compile(r"^\s*(?:\[[\d:]+\]\s*)?([A-Z][\w.'\-]*(?: [A-Z][\w.'\-]*){0,2}):\s+\S", re.M)


@dataclass
class RawTranscript:
    text: str
    title: Optional[str] = None
    date: Optional[dt.date] = None
    participants: List[str] = field(default_factory=list)


def parse_transcript(raw: str) -> RawTranscript:
    """Pull optional header lines (Meeting/Date/Attendees) and speaker labels out of the text."""
    title, date, attendees, body = None, None, [], []
    in_header = True
    for line in raw.splitlines():
        m = re.match(r"^\s*(meeting|title|date|attendees|participants)\s*:\s*(.+)$", line, re.I) if in_header else None
        if m:
            key, val = m.group(1).lower(), m.group(2).strip()
            if key in {"meeting", "title"}:
                title = val
            elif key == "date":
                try:
                    date = dt.date.fromisoformat(val)
                except ValueError:
                    pass
            else:
                attendees = [a.strip() for a in re.split(r"[,;]", val) if a.strip()]
        else:
            if line.strip():
                in_header = False
            body.append(line)
    text = "\n".join(body).strip()
    speakers = [s for s in dict.fromkeys(_SPEAKER.findall(text)) if s.lower() not in _HEADER_KEYS]
    participants = list(dict.fromkeys(attendees + speakers))
    return RawTranscript(text=text, title=title, date=date, participants=participants)


class TranscriptSource(ABC):
    @abstractmethod
    def load(self) -> RawTranscript: ...


class TextSource(TranscriptSource):
    def __init__(self, text: str):
        self.text = text

    def load(self) -> RawTranscript:
        return parse_transcript(self.text)


class FileSource(TextSource):
    def __init__(self, path: str | Path):
        super().__init__(Path(path).read_text(encoding="utf-8"))


class Transcriber(ABC):
    @abstractmethod
    def transcribe(self, audio_path: str | Path) -> str:
        """Return a speaker-labelled transcript ('Name: sentence' per line)."""


class WhisperTranscriber(Transcriber):
    """Integration point. Swap in faster-whisper / OpenAI / AssemblyAI (with diarization) here."""

    def transcribe(self, audio_path):
        raise NotImplementedError("Audio transcription is a planned extension: implement Transcriber "
                                  "(e.g. faster-whisper + pyannote diarization) and pass it to AudioSource.")


class AudioSource(TranscriptSource):
    def __init__(self, path: str | Path, transcriber: Transcriber):
        self.path, self.transcriber = path, transcriber

    def load(self) -> RawTranscript:
        return parse_transcript(self.transcriber.transcribe(self.path))
