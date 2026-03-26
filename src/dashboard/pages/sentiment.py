"""Sentiment analysis dashboard page."""

import httpx
import streamlit as st

from src.dashboard.components.charts import sentiment_pie_chart


def render(api_base_url: str):
    """Render the sentiment analysis page."""
    st.header("Sentiment Analysis")
    st.markdown("Analyze the sentiment of text using a RoBERTa-based model.")

    text_input = st.text_area(
        "Enter text to analyze:",
        height=150,
        placeholder="Type or paste your text here...",
    )

    if st.button("Analyze Sentiment", type="primary"):
        if not text_input.strip():
            st.warning("Please enter some text.")
            return

        with st.spinner("Analyzing sentiment..."):
            try:
                response = httpx.post(
                    f"{api_base_url}/analyze/sentiment",
                    json={"text": text_input},
                    timeout=30.0,
                )
                response.raise_for_status()
                data = response.json()
            except httpx.HTTPError as e:
                st.error(f"API error: {e}")
                return

        sentiment = data["sentiment"]

        # Display results
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Sentiment", sentiment["label"].upper())
        with col2:
            st.metric("Confidence", f"{sentiment['score']:.1%}")
        with col3:
            emoji = {"positive": "+", "neutral": "~", "negative": "-"}
            st.metric("Signal", emoji.get(sentiment["label"], "?"))

        # Color-coded result
        color_map = {"positive": "green", "neutral": "orange", "negative": "red"}
        color = color_map.get(sentiment["label"], "gray")
        st.markdown(
            f"**Result:** :{color}[{sentiment['label'].upper()}] "
            f"(confidence: {sentiment['score']:.4f})"
        )

    # Multi-text comparison
    st.divider()
    st.subheader("Compare Multiple Texts")
    texts_input = st.text_area(
        "Enter multiple texts (one per line):",
        height=150,
        key="multi_sentiment",
    )

    if st.button("Compare", key="compare_sentiment"):
        texts = [t.strip() for t in texts_input.strip().split("\n") if t.strip()]
        if not texts:
            st.warning("Please enter at least one text.")
            return

        with st.spinner(f"Analyzing {len(texts)} texts..."):
            try:
                response = httpx.post(
                    f"{api_base_url}/analyze/batch",
                    json={"texts": texts},
                    timeout=60.0,
                )
                response.raise_for_status()
                data = response.json()
            except httpx.HTTPError as e:
                st.error(f"API error: {e}")
                return

        # Summary pie chart
        counts = {}
        for r in data["results"]:
            label = r["sentiment"]["label"]
            counts[label] = counts.get(label, 0) + 1

        st.plotly_chart(sentiment_pie_chart(counts), use_container_width=True)

        # Detail table
        for r in data["results"]:
            s = r["sentiment"]
            color = {"positive": "green", "neutral": "orange", "negative": "red"}.get(
                s["label"], "gray"
            )
            st.markdown(
                f"- :{color}[**{s['label'].upper()}**] ({s['score']:.2%}) — {r['text'][:100]}"
            )
