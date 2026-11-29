"""Streamlit entry point: the research results page plus an interactive dashboard.

Run locally with `make app` (or `streamlit run streamlit_app.py`). On Streamlit Community
Cloud, point the app at this file. The dashboard (today's allocation, Allocation Lab and the
account simulator) is the second page in the top navigation (views/dashboard.py).
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from rpo.config import load_config
from rpo.webpage import render_page

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="FoliOpt", page_icon="📈", layout="wide")
cfg = load_config(ROOT / "configs" / "default.toml")


@st.cache_data(ttl=6 * 3600)
def page_html() -> str:
    return render_page(cfg, ROOT / "web" / "results_page.html")


def results_page() -> None:
    st.markdown("<style>.block-container{padding:3.2rem 0.5rem 0 0.5rem;max-width:100%}"
                "header[data-testid='stHeader']{background:transparent}</style>", unsafe_allow_html=True)
    try:
        components.html(page_html(), height=11200, scrolling=True)
    except Exception as e:
        st.error(f"The results could not be built: {e}")


st.navigation([
    st.Page(results_page, title="Results", icon="📊", default=True),
    st.Page(ROOT / "views" / "dashboard.py", url_path="dashboard", title="Dashboard", icon="🧭"),
], position="top").run()
