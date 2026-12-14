"""Streamlit entry point: `streamlit run streamlit_app.py`.

The UI lives in `meeting_summarizer/ui/app.py`. This file calls `main()` on
every script run — a bare `import` would execute the UI only once (Python caches
imports), leaving the page blank after the first interaction.
"""
from meeting_summarizer.ui.app import main

main()
