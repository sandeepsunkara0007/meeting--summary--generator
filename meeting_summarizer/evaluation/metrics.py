"""Evaluation metrics: precision/recall for decisions and action items, owner
and due-date accuracy, evidence-grounding rate and unsupported-decision rate."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, List

from ..config import Settings
from ..core.grounding import normalize
from ..core.service import MeetingSummarizer
from ..domain.schemas import Meeting
from ..ingestion import TextSource
from .dataset import DATASET, LabeledTranscript


def _match(a: str, b: str) -> bool:
    na, nb = normalize(a), normalize(b)
    if not na or not nb or len(na) < 3 or len(nb) < 3:
        return False
    return na in nb or nb in na


def _greedy_pairs(golds: List[str], cands: List[str]) -> List[tuple]:
    pairs, used = [], set()
    for gi, g in enumerate(golds):
        for ci, c in enumerate(cands):
            if ci in used:
                continue
            if _match(g, c):
                pairs.append((gi, ci))
                used.add(ci)
                break
    return pairs


def _precision_recall(golds: List[str], cands: List[str]) -> tuple:
    pairs = _greedy_pairs(golds, cands)
    tp = len(pairs)
    precision = tp / len(cands) if cands else (1.0 if not golds else 0.0)
    recall = tp / len(golds) if golds else 1.0
    return precision, recall, pairs


def compute_metrics(meeting: Meeting, labeled: LabeledTranscript) -> Dict[str, object]:
    decisions = [d.decision for d in meeting.decisions]
    d_prec, d_rec, d_pairs = _precision_recall(labeled.decisions, decisions)

    a_tasks = [a.task for a in meeting.action_items]
    gold_tasks = [a.task for a in labeled.action_items]
    a_prec, a_rec, a_pairs = _precision_recall(gold_tasks, a_tasks)

    # Owner accuracy over matched pairs.
    owner_correct = owner_total = 0
    for gi, ci in a_pairs:
        gold_owner = labeled.action_items[gi].owner
        got_owner = meeting.action_items[ci].owner
        owner_total += 1
        if normalize(gold_owner or "") == normalize(got_owner or ""):
            owner_correct += 1

    # Due-date accuracy over matched pairs whose gold specifies a date.
    due_correct = due_total = 0
    for gi, ci in a_pairs:
        gold_due = labeled.action_items[gi].due_date_iso
        if gold_due is None:
            continue
        due_total += 1
        if meeting.action_items[ci].due_date_iso == gold_due:
            due_correct += 1

    all_items = meeting.decisions + meeting.action_items
    grounding_rate = (sum(1 for i in all_items if i.grounded) / len(all_items)) if all_items else 1.0

    unsupported_decisions = sum(1 for d in meeting.decisions if not d.grounded)
    denom = len(meeting.decisions)
    unsupported_rate = unsupported_decisions / denom if denom else 0.0

    return {
        "decision_precision": round(d_prec, 4),
        "decision_recall": round(d_rec, 4),
        "action_item_precision": round(a_prec, 4),
        "action_item_recall": round(a_rec, 4),
        "owner_accuracy": round(owner_correct / owner_total, 4) if owner_total else None,
        "due_date_accuracy": round(due_correct / due_total, 4) if due_total else None,
        "evidence_grounding_rate": round(grounding_rate, 4),
        "unsupported_decision_rate": round(unsupported_rate, 4),
    }


@dataclass
class EvaluationReport:
    samples: List[Dict[str, object]] = field(default_factory=list)
    aggregate: Dict[str, object] = field(default_factory=dict)


def _mean(values: List[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


def run_evaluation(provider: str = "mock", settings: Settings | None = None) -> EvaluationReport:
    """Run the full labelled dataset. Uses ``drop_ungrounded=False`` so
    unsupported items are flagged (and counted) rather than silently dropped."""
    s = settings or Settings()
    s = Settings(**{**s.__dict__, "drop_ungrounded": False})
    svc = MeetingSummarizer.from_settings(s, provider)
    samples = []
    agg: Dict[str, List[float]] = {}
    for labeled in DATASET:
        meeting = svc.summarize(TextSource(labeled.text), title=labeled.title,
                                date=labeled.date, use_history=False)
        metrics = compute_metrics(meeting, labeled)
        for key, value in metrics.items():
            if value is not None:
                agg.setdefault(key, []).append(float(value))
        samples.append({"name": labeled.name, "metrics": metrics,
                        "extracted_decisions": len(meeting.decisions),
                        "extracted_action_items": len(meeting.action_items)})
    aggregate = {k: _mean(v) for k, v in agg.items()}
    return EvaluationReport(samples=samples, aggregate=aggregate)


def render_report(report: EvaluationReport, fmt: str = "json") -> str:
    if fmt == "json":
        return json.dumps({"aggregate": report.aggregate, "samples": report.samples}, indent=2)
    lines = ["# Evaluation Report", ""]
    lines.append("| Metric | Value |")
    lines.append("|---|---|")
    for k, v in report.aggregate.items():
        lines.append(f"| {k} | {v} |")
    lines += ["", "## Per sample", ""]
    for sample in report.samples:
        lines.append(f"### {sample['name']}")
        for k, v in sample["metrics"].items():
            lines.append(f"- {k}: {v}")
        lines.append("")
    return "\n".join(lines)
