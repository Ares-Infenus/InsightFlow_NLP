"""Streamlit main application."""

import streamlit as st

from src.config import settings
from src.dashboard.pages import batch_analysis, entities, sentiment, topics

st.set_page_config(
    page_title="NLP Enterprise Analyzer",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_BASE_URL = settings.api_base_url


def main():
    st.sidebar.title("NLP Enterprise Analyzer")
    st.sidebar.markdown("---")

    page = st.sidebar.radio(
        "Navigation",
        ["Sentiment Analysis", "Named Entities", "Topic Modeling", "Batch Analysis"],
    )

    # API health check
    with st.sidebar.expander("API Status"):
        import httpx

        try:
            resp = httpx.get(f"{API_BASE_URL}/health", timeout=5.0)
            resp.raise_for_status()
            health = resp.json()
            st.success(f"Status: {health['status']}")
            for model, loaded in health["models"].items():
                icon = "✅" if loaded else "❌"
                st.write(f"{icon} {model}")
        except Exception:
            st.error("API not reachable")

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "**NLP Enterprise Analyzer** v1.0.0\n\n"
        "Sentiment | NER | Topics"
    )

    # Render selected page
    if page == "Sentiment Analysis":
        sentiment.render(API_BASE_URL)
    elif page == "Named Entities":
        entities.render(API_BASE_URL)
    elif page == "Topic Modeling":
        topics.render(API_BASE_URL)
    elif page == "Batch Analysis":
        batch_analysis.render(API_BASE_URL)


if __name__ == "__main__":
    main()
