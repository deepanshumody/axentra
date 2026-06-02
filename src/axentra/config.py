from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration. All env vars are prefixed AXENTRA_."""

    model_config = SettingsConfigDict(env_prefix="AXENTRA_", env_file=".env", extra="ignore")

    database_url: str = "postgresql+psycopg://axentra:axentra@localhost:5432/axentra"
    statmodel_path: str = "artifacts/statmodel.pkl"
    embedding_dim: int = 16
    min_support: int = 20
    use_bedrock: bool = False
