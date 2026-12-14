"""Small labelled dataset used to evaluate extraction quality deterministically.

Each entry pairs a transcript with gold decisions and action items. These are
gold *phrases* that may appear as substrings of the extracted text, so the
evaluation works with any provider (mock, DeepSeek, ...).
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from typing import List


@dataclass(frozen=True)
class LabeledActionItem:
    task: str
    owner: str | None = None
    due_date_iso: str | None = None


@dataclass(frozen=True)
class LabeledTranscript:
    name: str
    text: str
    title: str
    date: dt.date
    decisions: List[str] = field(default_factory=list)
    action_items: List[LabeledActionItem] = field(default_factory=list)


_S1 = """Meeting: Project Atlas - Weekly Sync
Date: 2026-12-07
Attendees: Priya, Marcus, Elena, Sam

Priya: Thanks everyone. Let's start with the status of the payments migration.
Marcus: We finished the schema changes on staging. The only blocker is the load test, which keeps timing out above 500 requests per second.
Priya: Okay. Elena, do you think the timeout is the connection pool?
Elena: Probably. I'll investigate the pool settings and report back by Friday.
Priya: Great. Next topic, the launch date. Sam, where do we stand on the marketing side?
Sam: Marketing needs at least three weeks of notice. If we launch on January 20th we have to lock the date this week.
Marcus: I'm worried January 20th is tight given the load test issue.
Priya: Fair. After weighing it up, we've decided to move the launch to February 3rd.
Sam: Works for me. I will update the launch announcement draft by Wednesday.
Priya: Let's also talk about the vendor contract. Legal still hasn't signed off.
Marcus: I can ping legal tomorrow to get an update.
Priya: We also agreed to drop the legacy export feature from the first release.
Elena: Makes sense, nobody is using it.
Priya: Okay, that's it. Thanks everyone.
"""

_PROPOSAL = """Meeting: Beta Program Discussion
Date: 2026-12-14
Attendees: Priya, Sam, Elena

Priya: Let's talk about the beta program. Should we open it to 50 customers or 200?
Elena: I think 50 is safer, but I don't have strong data either way.
Sam: 200 would give us more signal, though it is riskier.
Priya: Let's not decide today. We'll revisit next week.
"""

DATASET: List[LabeledTranscript] = [
    LabeledTranscript(
        name="project-atlas-weekly-sync",
        text=_S1,
        title="Project Atlas - Weekly Sync",
        date=dt.date(2026, 12, 7),
        decisions=[
            "move the launch to February 3rd",
            "drop the legacy export feature from the first release",
        ],
        action_items=[
            LabeledActionItem("investigate the pool settings", owner="Elena",
                              due_date_iso="2026-12-11"),
            LabeledActionItem("update the launch announcement draft", owner="Sam",
                              due_date_iso="2026-12-09"),
            LabeledActionItem("ping legal", owner="Marcus", due_date_iso="2026-12-08"),
        ],
    ),
    LabeledTranscript(
        name="proposal-not-decision",
        text=_PROPOSAL,
        title="Beta Program Discussion",
        date=dt.date(2026, 12, 14),
        decisions=[],  # opinions and an explicit "let's not decide" -> no decisions
        action_items=[],
    ),
]
