"""Centralized settings using Pydantic BaseSettings."""

from pathlib import Path

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # HuggingFace
    hf_token: str = ""

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_workers: int = 1

    # Models
    sentiment_model: str = "cardiffnlp/twitter-roberta-base-sentiment-latest"
    spacy_model: str = "en_core_web_trf"
    lda_num_topics: int = 10
    random_seed: int = 42

    # Paths
    data_dir: Path = Path("./data")
    models_dir: Path = Path("./models")
    results_dir: Path = Path("./data/results")

    # Dashboard
    api_base_url: str = "http://localhost:8000"
    streamlit_port: int = 8501

    @property
    def raw_data_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_data_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def sample_data_dir(self) -> Path:
        return self.data_dir / "sample"

    @property
    def sentiment_model_dir(self) -> Path:
        return self.models_dir / "sentiment"

    @property
    def ner_model_dir(self) -> Path:
        return self.models_dir / "ner"

    @property
    def topics_model_dir(self) -> Path:
        return self.models_dir / "topics"

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8", "extra": "ignore"}


settings = Settings()
