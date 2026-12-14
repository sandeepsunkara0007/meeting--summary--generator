from .schemas import Meeting


def render_markdown(m: Meeting) -> str:
    out = [f"# {m.title}", f"*Date:* {m.date or 'unknown'}  |  *Participants:* {', '.join(m.participants) or 'unknown'}", ""]
    out.append("## Agenda / Topics")
    out += [f"{i}. **{a.title}** - {a.summary}" for i, a in enumerate(m.agenda, 1)] or ["_None identified_"]
    out += ["", "## Key Decisions"]
    out += [f"- {d.decision}" + (f" _(why: {d.rationale})_" if d.rationale else "") + ("" if d.grounded else " ⚠️ unverified")
            for d in m.decisions] or ["_No explicit decisions recorded_"]
    out += ["", "## Action Items", "| Task | Owner | Due |", "|---|---|---|"]
    out += [f"| {a.task} | {a.owner or '—'} | {a.due_date_iso or a.due_date or '—'} |" for a in m.action_items]
    if m.warnings:
        out += ["", "## Verification notes"] + [f"- {w}" for w in m.warnings]
    return "\n".join(out)
