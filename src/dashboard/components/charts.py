"""Plotly chart generation functions."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def sentiment_pie_chart(sentiment_counts: dict[str, int]) -> go.Figure:
    """Create a pie chart of sentiment distribution."""
    colors = {"positive": "#2ecc71", "neutral": "#f39c12", "negative": "#e74c3c"}

    labels = list(sentiment_counts.keys())
    values = list(sentiment_counts.values())
    chart_colors = [colors.get(label, "#95a5a6") for label in labels]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                marker=dict(colors=chart_colors),
                textinfo="label+percent",
                hole=0.3,
            )
        ]
    )
    fig.update_layout(title="Sentiment Distribution", showlegend=True)
    return fig


def sentiment_bar_chart(df: pd.DataFrame) -> go.Figure:
    """Create a bar chart of sentiment scores."""
    fig = px.bar(
        df,
        x="text",
        y="score",
        color="label",
        color_discrete_map={"positive": "#2ecc71", "neutral": "#f39c12", "negative": "#e74c3c"},
        title="Sentiment Scores",
    )
    fig.update_layout(xaxis_tickangle=-45, xaxis_title="", yaxis_title="Confidence Score")
    return fig


def entity_bar_chart(entity_counts: dict[str, int], title: str = "Entity Types") -> go.Figure:
    """Create a horizontal bar chart of entity type counts."""
    sorted_items = sorted(entity_counts.items(), key=lambda x: x[1], reverse=True)
    labels = [item[0] for item in sorted_items]
    values = [item[1] for item in sorted_items]

    fig = go.Figure(
        data=[
            go.Bar(
                x=values,
                y=labels,
                orientation="h",
                marker_color="#3498db",
            )
        ]
    )
    fig.update_layout(title=title, xaxis_title="Count", yaxis_title="Entity Type")
    return fig


def top_entities_chart(entities: list[dict], top_n: int = 15) -> go.Figure:
    """Create a bar chart of the most frequent entity texts."""
    from collections import Counter

    entity_texts = [e["text"] for e in entities]
    counts = Counter(entity_texts).most_common(top_n)

    if not counts:
        fig = go.Figure()
        fig.update_layout(title="No entities found")
        return fig

    labels = [c[0] for c in counts]
    values = [c[1] for c in counts]

    fig = go.Figure(data=[go.Bar(x=labels, y=values, marker_color="#9b59b6")])
    fig.update_layout(
        title=f"Top {top_n} Entities",
        xaxis_tickangle=-45,
        xaxis_title="Entity",
        yaxis_title="Frequency",
    )
    return fig


def topic_distribution_chart(topics: list[dict]) -> go.Figure:
    """Create a bar chart of topic probabilities for a document."""
    if not topics:
        fig = go.Figure()
        fig.update_layout(title="No topic data")
        return fig

    labels = [f"Topic {t['topic_id']}" for t in topics]
    values = [t["probability"] for t in topics]

    fig = go.Figure(data=[go.Bar(x=labels, y=values, marker_color="#1abc9c")])
    fig.update_layout(
        title="Topic Distribution",
        xaxis_title="Topic",
        yaxis_title="Probability",
    )
    return fig
