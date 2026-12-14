"""Command-line interface: `python -m meeting_summarizer.cli summarize <file>`."""
from __future__ import annotations

import argparse
import datetime as dt
import sys

from ..core.render import render_markdown
from ..core.service import MeetingSummarizer
from ..domain.schemas import Section
from ..ingestion import FileSource


def main(argv=None):
    p = argparse.ArgumentParser(prog="meeting-summarizer")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("summarize", help="Summarize a transcript file")
    s.add_argument("file")
    s.add_argument("--title")
    s.add_argument("--date", type=dt.date.fromisoformat)
    s.add_argument("--no-history", action="store_true")
    s.add_argument("--provider", default="auto", choices=["auto", "deepseek", "anthropic", "mock"])
    s.add_argument("--json", action="store_true")
    r = sub.add_parser("regen", help="Regenerate one section of a stored meeting")
    r.add_argument("meeting_id")
    r.add_argument("section", choices=[x.value for x in Section])
    r.add_argument("--guidance")
    r.add_argument("--provider", default="auto", choices=["auto", "deepseek", "anthropic", "mock"])
    a = p.parse_args(argv)

    svc = MeetingSummarizer.from_settings(provider=a.provider)
    if a.cmd == "summarize":
        m = svc.summarize(FileSource(a.file), title=a.title, date=a.date, use_history=not a.no_history)
    else:
        m = svc.store.get(a.meeting_id)
        if not m:
            sys.exit(f"No meeting {a.meeting_id}")
        m = svc.regenerate_section(m, a.section, a.guidance)
    print(m.model_dump_json(indent=2) if getattr(a, "json", False) else render_markdown(m))
    print(f"\n(meeting id: {m.id} | model: {m.model})", file=sys.stderr)


if __name__ == "__main__":
    main()
