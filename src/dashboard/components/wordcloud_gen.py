"""Word cloud generator for topic visualization."""

import matplotlib.pyplot as plt
from wordcloud import WordCloud


def generate_topic_wordcloud(words: list[str], weights: list[float]) -> plt.Figure:
    """Generate a word cloud from topic words and their weights.

    Args:
        words: List of topic words.
        weights: Corresponding word weights/probabilities.

    Returns:
        Matplotlib Figure with the word cloud.
    """
    word_freq = dict(zip(words, weights, strict=False))

    wc = WordCloud(
        width=800,
        height=400,
        background_color="white",
        colormap="viridis",
        max_words=50,
        relative_scaling=0.5,
    ).generate_from_frequencies(word_freq)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    plt.tight_layout(pad=0)

    return fig


def generate_text_wordcloud(text: str) -> plt.Figure:
    """Generate a word cloud from raw text."""
    wc = WordCloud(
        width=800,
        height=400,
        background_color="white",
        colormap="plasma",
        max_words=100,
    ).generate(text)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    plt.tight_layout(pad=0)

    return fig
