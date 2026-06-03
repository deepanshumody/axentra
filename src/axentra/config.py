from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_biomarker_families() -> dict[str, list[str]]:
    """Default oncology biomarker families -> CT.gov search terms.

    Family keys are stable identifiers used as the per-family backtest slice;
    each value is the list of free-text search terms expanded into the v2
    search query when building the scrape worklist.
    """
    return {
        "EGFR_ALK_NSCLC": [
            "EGFR non-small cell lung cancer",
            "ALK non-small cell lung cancer",
            "EGFR mutation NSCLC",
            "ALK rearrangement NSCLC",
        ],
        "HER2": [
            "HER2 positive breast cancer",
            "HER2 amplified gastric cancer",
            "ERBB2 cancer",
        ],
        "PD_L1_IO": [
            "PD-L1 immunotherapy",
            "PD-1 checkpoint inhibitor",
            "PD-L1 expression solid tumor",
        ],
        "BRAF_MEK_MELANOMA": [
            "BRAF melanoma",
            "BRAF V600E melanoma",
            "MEK inhibitor melanoma",
        ],
    }


class Settings(BaseSettings):
    """Runtime configuration. All env vars are prefixed AXENTRA_."""

    model_config = SettingsConfigDict(env_prefix="AXENTRA_", env_file=".env", extra="ignore")

    # --- Phase 1 ---
    database_url: str = "postgresql+psycopg://axentra:axentra@localhost:5432/axentra"
    statmodel_path: str = "artifacts/statmodel.pkl"
    embedding_dim: int = 16
    min_support: int = 20
    use_bedrock: bool = False

    # --- Phase 2: Bedrock + models ---
    bedrock_region: str = "us-east-1"
    extraction_model_id: str = "us.anthropic.claude-sonnet-4-6-20260514-v1:0"
    explanation_model_id: str = "us.anthropic.claude-sonnet-4-6-20260514-v1:0"
    judge_model_id: str = "us.anthropic.claude-sonnet-4-6-20260514-v1:0"
    embedding_model_id: str = "amazon.titan-embed-text-v2:0"

    # --- Phase 2: embeddings ---
    embedding_provider: str = "bedrock"
    real_embedding_dim: int = 1024

    # --- Phase 2: corpus + scrape ---
    corpus_raw_dir: str = "data/corpus/raw"
    scrape_max_rpm: int = 45
    scrape_max_connections: int = 4

    # --- Phase 2: per-family backtest slicing ---
    biomarker_families: dict[str, list[str]] = Field(default_factory=_default_biomarker_families)
