"""Streamlit UI (kept free of business logic)."""
from pathlib import Path

import pandas as pd
import streamlit as st

from meeting_summarizer import MeetingSummarizer, Settings
from meeting_summarizer.core.render import render_markdown
from meeting_summarizer.domain.sections import SECTIONS
from meeting_summarizer.ingestion import TextSource

st.set_page_config(page_title="Smart Meeting Summarizer", page_icon="📝", layout="wide")


@st.cache_resource
def get_service(provider: str) -> MeetingSummarizer:
    return MeetingSummarizer.from_settings(Settings(), provider)


def rows_from_editor(df: pd.DataFrame):
    return df.astype(object).where(df.notna(), None).to_dict("records")


def main():
    st.title("📝 Smart Meeting Summary Generator")

    with st.sidebar:
        provider = st.selectbox("LLM provider", ["auto", "deepseek", "anthropic", "mock"],
                                help="auto = DeepSeek if DEEPSEEK_API_KEY is set, else Claude if "
                                     "ANTHROPIC_API_KEY is set, else offline mock")
        use_history = st.checkbox("Use past meetings (RAG)", value=True)
    try:
        svc = get_service(provider)
    except Exception as e:  # e.g. anthropic selected without key
        st.error(str(e))
        st.stop()
    st.sidebar.caption(f"Model: `{svc.llm.name}`")
    st.session_state.setdefault("ver", 0)

    with st.sidebar:
        st.subheader("Past meetings")
        for pm in reversed(svc.store.list()):
            if st.button(f"{pm.date or 'undated'} - {pm.title}", key=f"load-{pm.id}"):
                st.session_state.meeting_id = pm.id
                st.session_state.ver += 1

    # ---------- input ----------
    samples = {p.name: p for p in sorted(Path("samples").glob("*.txt"))}
    mode = st.radio("Input", ["Paste text", "Sample transcript", "Upload .txt"], horizontal=True)
    text = ""
    if mode == "Paste text":
        text = st.text_area("Transcript or notes", height=220, placeholder="Priya: Let's start with ...")
    elif mode == "Sample transcript":
        choice = st.selectbox("Sample", list(samples))
        text = samples[choice].read_text(encoding="utf-8")
        st.text_area("Preview", text, height=200, disabled=True)
    else:
        up = st.file_uploader("Transcript file", type=["txt", "md"])
        text = up.read().decode("utf-8") if up else ""

    c1, c2 = st.columns(2)
    title = c1.text_input("Title (optional)")
    date = c2.date_input("Date (optional)", value=None)

    if st.button("Generate summary", type="primary", disabled=not text.strip()):
        with st.spinner("Extracting and verifying..."):
            m = svc.summarize(TextSource(text), title=title or None, date=date or None, use_history=use_history)
        st.session_state.meeting_id = m.id
        st.session_state.ver += 1

    meeting = svc.store.get(st.session_state.get("meeting_id", "")) if st.session_state.get("meeting_id") else None

    # ---------- output / editing ----------
    if meeting:
        st.divider()
        st.header(meeting.title)
        st.caption(f"{meeting.date or 'undated'} | participants: {', '.join(meeting.participants) or 'unknown'} | "
                   f"model: {meeting.model}")
        if meeting.warnings:
            with st.expander(f"⚠️ Verification notes ({len(meeting.warnings)})"):
                for w in meeting.warnings:
                    st.write("- " + w)

        for sec, spec in SECTIONS.items():
            st.subheader(spec.label)
            items = getattr(meeting, sec.value)
            df = pd.DataFrame([{c: getattr(i, c) for c in spec.columns} for i in items], columns=list(spec.columns))
            disabled = [c for c in spec.columns if c not in spec.editable]
            key = f"{meeting.id}-{sec.value}-{st.session_state.ver}"
            edited = st.data_editor(df, num_rows="dynamic", width="stretch", hide_index=True,
                                    disabled=disabled, key=f"ed-{key}")
            b1, b2, b3 = st.columns([1, 3, 1])
            if b1.button("💾 Save edits", key=f"save-{key}"):
                svc.update_section(meeting, sec, rows_from_editor(edited))
                st.session_state.ver += 1
                st.rerun()
            guidance = b2.text_input("Guidance for regeneration (optional)", key=f"g-{key}",
                                     placeholder="e.g. only include items with deadlines")
            if b3.button("🔄 Regenerate", key=f"regen-{key}"):
                with st.spinner(f"Regenerating {spec.label}..."):
                    svc.regenerate_section(meeting, sec, guidance or None)
                st.session_state.ver += 1
                st.rerun()

        st.divider()
        md = render_markdown(meeting)
        st.download_button("⬇️ Download Markdown", md, file_name=f"{meeting.title}.md")
        with st.expander("Rendered summary"):
            st.markdown(md)
        with st.expander("Source transcript"):
            st.text(meeting.transcript)
