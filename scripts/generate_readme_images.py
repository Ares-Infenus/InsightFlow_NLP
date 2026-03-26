"""Generate professional images for README.md documentation."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from pathlib import Path


def setup_style():
    """Configure dark theme matching GitHub dark mode."""
    plt.rcParams.update({
        "figure.facecolor": "#0d1117",
        "axes.facecolor": "#161b22",
        "text.color": "#c9d1d9",
        "axes.labelcolor": "#c9d1d9",
        "xtick.color": "#8b949e",
        "ytick.color": "#8b949e",
        "axes.edgecolor": "#30363d",
        "grid.color": "#21262d",
        "font.family": "DejaVu Sans",
        "font.size": 11,
    })


COLORS = {
    "green": "#3fb950",
    "blue": "#58a6ff",
    "purple": "#bc8cff",
    "orange": "#f0883e",
    "red": "#f85149",
    "yellow": "#d29922",
    "cyan": "#39d2c0",
    "gray": "#8b949e",
}


def generate_sentiment_performance(out: Path):
    """Generate sentiment model performance chart."""
    fig, ax = plt.subplots(figsize=(10, 5))

    categories = ["Negative", "Neutral", "Positive", "Macro Avg", "Weighted Avg"]
    precision = [0.720, 0.334, 0.797, 0.617, 0.674]
    recall = [0.806, 0.238, 0.815, 0.620, 0.697]
    f1 = [0.761, 0.278, 0.806, 0.615, 0.683]

    x = np.arange(len(categories))
    w = 0.25

    bars1 = ax.bar(x - w, precision, w, label="Precision", color=COLORS["blue"], alpha=0.9)
    bars2 = ax.bar(x, recall, w, label="Recall", color=COLORS["green"], alpha=0.9)
    bars3 = ax.bar(x + w, f1, w, label="F1-Score", color=COLORS["purple"], alpha=0.9)

    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0, h + 0.01,
                f"{h:.2f}", ha="center", va="bottom", fontsize=8, color="#c9d1d9",
            )

    ax.set_ylabel("Score")
    ax.set_title(
        "Sentiment Analysis \u2014 Model Performance by Class",
        fontsize=14, fontweight="bold", pad=15,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper right", framealpha=0.3, edgecolor="#30363d")
    ax.grid(axis="y", alpha=0.3)
    ax.axhline(y=0.85, color=COLORS["yellow"], linestyle="--", alpha=0.4)
    ax.text(4.5, 0.86, "Target: 0.85", color=COLORS["yellow"], fontsize=8, ha="right", alpha=0.7)

    plt.tight_layout()
    fig.savefig(out / "sentiment_performance.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  [OK] sentiment_performance.png")


def generate_metrics_dashboard(out: Path):
    """Generate system metrics gauges."""
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))

    metrics = [
        ("Accuracy", 0.697, 0.85, COLORS["blue"]),
        ("F1 Macro", 0.615, 0.83, COLORS["purple"]),
        ("Coherence (C_v)", 0.527, 0.45, COLORS["green"]),
        ("Throughput", 350.4, 100, COLORS["cyan"]),
    ]

    for ax, (name, value, target, color) in zip(axes, metrics):
        if name == "Throughput":
            ratio = min(value / 500, 1.0)
            display = f"{value:.0f}"
            unit = "samples/min"
            target_txt = f"Target: {target:.0f}"
        else:
            ratio = value
            display = f"{value:.3f}"
            unit = ""
            target_txt = f"Target: {target:.2f}"

        theta = np.linspace(0.75 * np.pi, 0.25 * np.pi, 100)
        ax.plot(np.cos(theta), np.sin(theta), color="#30363d", linewidth=12, solid_capstyle="round")

        n_fill = int(ratio * 100)
        if n_fill > 0:
            theta_fill = np.linspace(
                0.75 * np.pi,
                0.75 * np.pi - ratio * 0.5 * np.pi * 2,
                max(n_fill, 2),
            )
            ax.plot(
                np.cos(theta_fill), np.sin(theta_fill),
                color=color, linewidth=12, solid_capstyle="round",
            )

        met = value >= target
        status_color = COLORS["green"] if met else COLORS["orange"]
        status = "PASS" if met else "BELOW"

        ax.text(0, 0, display, ha="center", va="center", fontsize=18, fontweight="bold", color=color)
        ax.text(0, -0.35, unit, ha="center", va="center", fontsize=8, color=COLORS["gray"])
        ax.text(0, -0.6, target_txt, ha="center", va="center", fontsize=7, color=COLORS["gray"])
        ax.text(
            0, -0.85, status, ha="center", va="center", fontsize=9, fontweight="bold",
            color=status_color,
            bbox=dict(boxstyle="round,pad=0.2", facecolor=status_color, alpha=0.15, edgecolor="none"),
        )
        ax.set_title(name, fontsize=11, fontweight="bold", pad=10)
        ax.set_xlim(-1.4, 1.4)
        ax.set_ylim(-1.1, 1.3)
        ax.set_aspect("equal")
        ax.axis("off")

    fig.suptitle("System Performance Metrics", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out / "metrics_dashboard.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  [OK] metrics_dashboard.png")


def generate_architecture(out: Path):
    """Generate system architecture diagram."""
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    ax.axis("off")

    def draw_box(x, y, w, h, text, color):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.1",
            facecolor=color, alpha=0.15, edgecolor=color, linewidth=1.5,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=9, fontweight="bold", color=color)

    def draw_arrow(x1, y1, x2, y2, color="#8b949e"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color=color, lw=1.5))

    ax.text(7, 7.6, "InsightFlow NLP \u2014 System Architecture",
            ha="center", fontsize=16, fontweight="bold", color="#f0f6fc")

    ax.text(0.3, 7.0, "DATA LAYER", fontsize=8, color=COLORS["gray"], fontstyle="italic")
    ax.text(0.3, 5.0, "MODEL LAYER", fontsize=8, color=COLORS["gray"], fontstyle="italic")
    ax.text(0.3, 3.0, "SERVICE LAYER", fontsize=8, color=COLORS["gray"], fontstyle="italic")
    ax.text(0.3, 1.0, "PRESENTATION LAYER", fontsize=8, color=COLORS["gray"], fontstyle="italic")

    # Data layer
    draw_box(1, 6.2, 3.5, 0.8, "Amazon Reviews\n(HuggingFace Hub)", COLORS["blue"])
    draw_box(5.5, 6.2, 3, 0.8, "Data Processor\nClean \u00b7 Split \u00b7 Sample", COLORS["cyan"])
    draw_box(9.5, 6.2, 3.5, 0.8, "User Input\nText \u00b7 CSV Upload", COLORS["green"])

    # Model layer
    draw_box(0.5, 4.2, 3.5, 0.8, "Sentiment\nRoBERTa (cardiffnlp)", COLORS["purple"])
    draw_box(5, 4.2, 3.5, 0.8, "NER\nspaCy Transformer", COLORS["orange"])
    draw_box(9.5, 4.2, 3.5, 0.8, "Topics\nGensim LDA", COLORS["yellow"])

    # Service layer
    draw_box(3, 2.2, 7.5, 0.8,
             "FastAPI  \u00b7  REST API  \u00b7  Port 8000\n"
             "/sentiment  /ner  /topics  /full  /batch  /health",
             COLORS["blue"])

    # Presentation layer
    draw_box(3, 0.3, 7.5, 0.8,
             "Streamlit Dashboard  \u00b7  Port 8501\n"
             "Sentiment \u00b7 Entities \u00b7 Topics \u00b7 Batch Analysis",
             COLORS["green"])

    # Arrows
    draw_arrow(2.75, 6.2, 5.5, 6.6, COLORS["cyan"])
    draw_arrow(8.5, 6.2, 9.5, 6.6, COLORS["green"])
    draw_arrow(7, 6.2, 7, 5.1, COLORS["gray"])
    draw_arrow(2.25, 4.2, 5, 3.0, COLORS["purple"])
    draw_arrow(6.75, 4.2, 6.75, 3.0, COLORS["orange"])
    draw_arrow(11.25, 4.2, 8.5, 3.0, COLORS["yellow"])
    draw_arrow(6.75, 2.2, 6.75, 1.1, COLORS["blue"])

    docker_rect = mpatches.FancyBboxPatch(
        (0.1, 0.1), 13.8, 7.3, boxstyle="round,pad=0.15",
        facecolor="none", edgecolor=COLORS["cyan"], linewidth=2, linestyle="--",
    )
    ax.add_patch(docker_rect)
    ax.text(13.5, 0.3, "Docker Compose", fontsize=8, color=COLORS["cyan"],
            ha="right", fontstyle="italic")

    plt.tight_layout()
    fig.savefig(out / "architecture.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  [OK] architecture.png")


def generate_api_reference(out: Path):
    """Generate API endpoints reference image."""
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.axis("off")

    rect = mpatches.FancyBboxPatch(
        (0.02, 0.02), 0.96, 0.96, transform=ax.transAxes,
        boxstyle="round,pad=0.02", facecolor="#161b22", edgecolor="#30363d", linewidth=1,
        zorder=0,
    )
    ax.add_patch(rect)

    endpoints = [
        ("GET", "/health", "Service health + model status", "< 10ms"),
        ("POST", "/analyze/sentiment", "Single text sentiment analysis", "~ 170ms"),
        ("POST", "/analyze/ner", "Named entity recognition", "~ 150ms"),
        ("POST", "/analyze/topics", "Topic distribution analysis", "~ 50ms"),
        ("GET", "/analyze/topics/list", "List all discovered topics", "< 10ms"),
        ("POST", "/analyze/full", "Combined analysis (all 3 models)", "~ 370ms"),
        ("POST", "/analyze/batch", "Batch analysis (JSON, max 500)", "varies"),
        ("POST", "/analyze/batch/csv", "Batch analysis (CSV upload)", "varies"),
    ]

    col_x = [0.05, 0.15, 0.45, 0.82]
    headers = ["Method", "Endpoint", "Description", "Latency"]
    for x, h in zip(col_x, headers):
        ax.text(x, 0.95, h, fontsize=10, fontweight="bold", color="#f0f6fc",
                transform=ax.transAxes, zorder=2)

    ax.plot([0.03, 0.97], [0.92, 0.92], color="#30363d", linewidth=1,
            transform=ax.transAxes, zorder=2)

    for i, (method, path, desc, latency) in enumerate(endpoints):
        y = 0.88 - i * 0.095
        method_color = COLORS["green"] if method == "GET" else COLORS["blue"]

        ax.text(
            col_x[0], y, method, fontsize=9, fontweight="bold", color=method_color,
            transform=ax.transAxes, zorder=2,
            bbox=dict(boxstyle="round,pad=0.15", facecolor=method_color,
                      alpha=0.15, edgecolor="none"),
        )
        ax.text(col_x[1], y, path, fontsize=9, fontfamily="monospace",
                color=COLORS["cyan"], transform=ax.transAxes, zorder=2)
        ax.text(col_x[2], y, desc, fontsize=9, color="#c9d1d9",
                transform=ax.transAxes, zorder=2)
        ax.text(col_x[3], y, latency, fontsize=9, color=COLORS["gray"],
                transform=ax.transAxes, zorder=2)

        if i < len(endpoints) - 1:
            ax.plot([0.03, 0.97], [y - 0.045, y - 0.045], color="#21262d",
                    linewidth=0.5, transform=ax.transAxes, zorder=2)

    ax.set_title("API Endpoints Reference", fontsize=14, fontweight="bold", pad=15)
    plt.tight_layout()
    fig.savefig(out / "api_endpoints.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  [OK] api_endpoints.png")


if __name__ == "__main__":
    setup_style()
    out = Path("docs/screenshots")
    out.mkdir(parents=True, exist_ok=True)

    print("Generating README images...")
    generate_sentiment_performance(out)
    generate_metrics_dashboard(out)
    generate_architecture(out)
    generate_api_reference(out)
    print("\nAll images generated successfully!")
