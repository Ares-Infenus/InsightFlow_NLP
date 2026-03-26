"""Batch analysis dashboard page."""

import httpx
import pandas as pd
import streamlit as st

from src.dashboard.components.charts import entity_bar_chart, sentiment_pie_chart


def render(api_base_url: str):
    """Render the batch analysis page."""
    st.header("Batch Analysis")
    st.markdown("Upload a CSV file or enter multiple texts for bulk analysis.")

    tab1, tab2 = st.tabs(["CSV Upload", "Text List"])

    with tab1:
        uploaded_file = st.file_uploader("Upload CSV (must have 'text' column)", type=["csv"])

        if uploaded_file and st.button("Analyze CSV", type="primary"):
            with st.spinner("Analyzing CSV..."):
                try:
                    response = httpx.post(
                        f"{api_base_url}/analyze/batch/csv",
                        files={"file": (uploaded_file.name, uploaded_file.getvalue(), "text/csv")},
                        timeout=120.0,
                    )
                    response.raise_for_status()
                    data = response.json()
                except httpx.HTTPError as e:
                    st.error(f"API error: {e}")
                    return

            _display_batch_results(data)

    with tab2:
        texts_input = st.text_area(
            "Enter texts (one per line):",
            height=200,
            key="batch_texts",
        )

        if st.button("Analyze Texts", type="primary", key="analyze_batch_texts"):
            texts = [t.strip() for t in texts_input.strip().split("\n") if t.strip()]
            if not texts:
                st.warning("Please enter at least one text.")
                return

            with st.spinner(f"Analyzing {len(texts)} texts..."):
                try:
                    response = httpx.post(
                        f"{api_base_url}/analyze/batch",
                        json={"texts": texts},
                        timeout=120.0,
                    )
                    response.raise_for_status()
                    data = response.json()
                except httpx.HTTPError as e:
                    st.error(f"API error: {e}")
                    return

            _display_batch_results(data)


def _display_batch_results(data: dict):
    """Display batch analysis results."""
    results = data["results"]
    st.success(f"Analyzed {data['total']} texts.")

    # Sentiment summary
    st.subheader("Sentiment Distribution")
    sentiment_counts = {}
    for r in results:
        label = r["sentiment"]["label"]
        sentiment_counts[label] = sentiment_counts.get(label, 0) + 1

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(sentiment_pie_chart(sentiment_counts), use_container_width=True)
    with col2:
        for label, count in sorted(sentiment_counts.items()):
            pct = count / len(results) * 100
            st.metric(label.capitalize(), f"{count} ({pct:.1f}%)")

    # Entity summary
    st.subheader("Entity Summary")
    all_entity_counts = {}
    for r in results:
        for label, count in r["ner"]["entity_counts"].items():
            all_entity_counts[label] = all_entity_counts.get(label, 0) + count

    if all_entity_counts:
        st.plotly_chart(entity_bar_chart(all_entity_counts), use_container_width=True)

    # Results table
    st.subheader("Detailed Results")
    rows = []
    for r in results:
        rows.append(
            {
                "Text": r["text"][:100] + ("..." if len(r["text"]) > 100 else ""),
                "Sentiment": r["sentiment"]["label"],
                "Confidence": f"{r['sentiment']['score']:.2%}",
                "Entities": r["ner"]["total_entities"],
            }
        )

    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True)

    # Download results
    csv = df.to_csv(index=False)
    st.download_button(
        "Download Results CSV",
        csv,
        "analysis_results.csv",
        "text/csv",
    )
