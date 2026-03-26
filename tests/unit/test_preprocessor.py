"""Unit tests for the text preprocessor."""

import pandas as pd

from src.data.preprocessor import (
    add_sentiment_label,
    clean_text,
    normalize_unicode,
    preprocess_dataframe,
    remove_extra_whitespace,
    remove_html_tags,
    remove_urls,
)


class TestCleanText:
    def test_removes_html_tags(self):
        assert remove_html_tags("<p>Hello <b>world</b></p>") == " Hello  world  "

    def test_removes_urls(self):
        assert "http" not in remove_urls("Check https://example.com for details")

    def test_normalizes_unicode(self):
        result = normalize_unicode("café résumé")
        assert "é" not in result

    def test_removes_extra_whitespace(self):
        assert remove_extra_whitespace("  hello   world  ") == "hello world"

    def test_clean_text_pipeline(self):
        text = "<p>Check https://example.com for  more  info!</p>"
        result = clean_text(text)
        assert "<p>" not in result
        assert "https://" not in result
        assert "  " not in result

    def test_clean_text_empty_input(self):
        assert clean_text("") == ""
        assert clean_text("   ") == ""
        assert clean_text(None) == ""

    def test_clean_text_preserves_content(self):
        text = "This is a great product"
        assert clean_text(text) == text


class TestSentimentLabel:
    def test_negative_ratings(self):
        assert add_sentiment_label(1) == "negative"
        assert add_sentiment_label(2) == "negative"

    def test_neutral_rating(self):
        assert add_sentiment_label(3) == "neutral"

    def test_positive_ratings(self):
        assert add_sentiment_label(4) == "positive"
        assert add_sentiment_label(5) == "positive"


class TestPreprocessDataframe:
    def test_basic_preprocessing(self):
        df = pd.DataFrame(
            {
                "text": ["Great product!", "<b>Bad</b> item", "  "],
                "rating": [5, 1, 3],
            }
        )
        result = preprocess_dataframe(df)

        assert "clean_text" in result.columns
        assert "sentiment_label" in result.columns
        assert "text_length" in result.columns
        assert "word_count" in result.columns
        # Empty text row should be dropped
        assert len(result) == 2

    def test_html_cleaned_in_dataframe(self):
        df = pd.DataFrame({"text": ["<p>Hello</p>"], "rating": [5]})
        result = preprocess_dataframe(df)
        assert "<p>" not in result["clean_text"].iloc[0]
