"""NER (Named Entity Recognition) dashboard page."""

import httpx
import streamlit as st

from src.dashboard.components.charts import entity_bar_chart, top_entities_chart


def render(api_base_url: str):
    """Render the NER analysis page."""
    st.header("Named Entity Recognition")
    st.markdown("Extract and visualize named entities (people, organizations, locations, etc.).")

    text_input = st.text_area(
        "Enter text to analyze:",
        height=150,
        placeholder="Type or paste your text here...",
    )

    if st.button("Extract Entities", type="primary"):
        if not text_input.strip():
            st.warning("Please enter some text.")
            return

        with st.spinner("Extracting entities..."):
            try:
                response = httpx.post(
                    f"{api_base_url}/analyze/ner",
                    json={"text": text_input},
                    timeout=30.0,
                )
                response.raise_for_status()
                data = response.json()
            except httpx.HTTPError as e:
                st.error(f"API error: {e}")
                return

        ner = data["ner"]

        # Summary metrics
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Total Entities", ner["total_entities"])
        with col2:
            st.metric("Entity Types", len(ner["entity_counts"]))

        if not ner["entities"]:
            st.info("No entities found in the text.")
            return

        # Charts
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(
                entity_bar_chart(ner["entity_counts"]),
                use_container_width=True,
            )
        with col2:
            st.plotly_chart(
                top_entities_chart(ner["entities"]),
                use_container_width=True,
            )

        # Entity details table
        st.subheader("Entity Details")
        for entity in ner["entities"]:
            st.markdown(f"- **{entity['text']}** `{entity['label']}`")

        # Highlighted text
        st.subheader("Annotated Text")
        highlighted = text_input
        for entity in sorted(ner["entities"], key=lambda e: e["start"], reverse=True):
            start, end = entity["start"], entity["end"]
            highlighted = (
                highlighted[:start]
                + f"**[{highlighted[start:end]}]({entity['label']})**"
                + highlighted[end:]
            )
        st.markdown(highlighted)
