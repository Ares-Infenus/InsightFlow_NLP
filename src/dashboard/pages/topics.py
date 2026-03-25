"""Topic modeling dashboard page."""

import streamlit as st
import httpx

from src.dashboard.components.charts import topic_distribution_chart
from src.dashboard.components.wordcloud_gen import generate_topic_wordcloud


def render(api_base_url: str):
    """Render the topic modeling page."""
    st.header("Topic Modeling")
    st.markdown("Discover topics in your text using LDA (Latent Dirichlet Allocation).")

    # Show available topics
    with st.expander("View Discovered Topics", expanded=False):
        try:
            response = httpx.get(f"{api_base_url}/analyze/topics/list", timeout=10.0)
            response.raise_for_status()
            topics_data = response.json()

            st.write(f"**{topics_data['num_topics']} topics discovered**")

            for topic in topics_data["topics"]:
                st.markdown(f"**Topic {topic['topic_id']}:** {', '.join(topic['words'][:7])}")

                # Word cloud for each topic
                fig = generate_topic_wordcloud(topic["words"], topic["weights"])
                st.pyplot(fig)

        except httpx.HTTPError:
            st.warning(
                "Topic model not available. Train it with `make train-topics`."
            )

    # Analyze single text
    st.divider()
    text_input = st.text_area(
        "Enter text to analyze:",
        height=150,
        placeholder="Type or paste your text here...",
    )

    if st.button("Analyze Topics", type="primary"):
        if not text_input.strip():
            st.warning("Please enter some text.")
            return

        with st.spinner("Analyzing topics..."):
            try:
                response = httpx.post(
                    f"{api_base_url}/analyze/topics",
                    json={"text": text_input},
                    timeout=30.0,
                )
                response.raise_for_status()
                data = response.json()
            except httpx.HTTPError as e:
                st.error(f"API error: {e}")
                return

        topics = data["topics"]

        # Dominant topic
        if topics.get("dominant_topic"):
            dt = topics["dominant_topic"]
            st.metric(
                "Dominant Topic",
                f"Topic {dt['topic_id']}",
                f"{dt['probability']:.1%}",
            )

        # Topic distribution chart
        if topics.get("topics"):
            st.plotly_chart(
                topic_distribution_chart(topics["topics"]),
                use_container_width=True,
            )
