import json

from meeting_summarizer.config import Settings
from meeting_summarizer.evaluation import render_report, run_evaluation


def _settings(tmp_path):
    return Settings(embedding_backend="hash",
                    database_url=f"sqlite:///{(tmp_path / 'm.db').as_posix()}",
                    chroma_dir=tmp_path / "chroma")


def test_proposal_is_not_a_decision(tmp_path):
    report = run_evaluation("mock", _settings(tmp_path))
    proposal = next(s for s in report.samples if s["name"] == "proposal-not-decision")
    assert proposal["extracted_decisions"] == 0
    assert proposal["metrics"]["decision_recall"] == 1.0
    assert proposal["metrics"]["decision_precision"] == 1.0


def test_sample_metrics_are_accurate(tmp_path):
    report = run_evaluation("mock", _settings(tmp_path))
    s1 = next(s for s in report.samples if s["name"] == "project-atlas-weekly-sync")
    m = s1["metrics"]
    assert m["decision_recall"] == 1.0
    assert m["action_item_recall"] == 1.0
    assert m["owner_accuracy"] == 1.0
    assert m["due_date_accuracy"] == 1.0
    assert m["evidence_grounding_rate"] == 1.0
    assert m["unsupported_decision_rate"] == 0.0


def test_render_report_formats(tmp_path):
    report = run_evaluation("mock", _settings(tmp_path))
    data = json.loads(render_report(report, "json"))
    assert "aggregate" in data and "samples" in data
    md = render_report(report, "markdown")
    assert md.startswith("# Evaluation Report")
    assert "decision_precision" in md
