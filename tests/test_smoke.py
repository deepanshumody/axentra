from axentra import __version__
from axentra.config import Settings


def test_version_is_a_nonempty_string() -> None:
    assert isinstance(__version__, str)
    assert __version__ != ""


def test_settings_defaults() -> None:
    settings = Settings()
    assert settings.database_url.startswith("postgresql")
    assert settings.statmodel_path == "artifacts/statmodel.pkl"
    assert settings.embedding_dim == 16


def test_settings_env_override(monkeypatch: object) -> None:
    import os

    os.environ["AXENTRA_DATABASE_URL"] = "postgresql+psycopg://u:p@localhost:5432/test"
    try:
        settings = Settings()
        assert settings.database_url == "postgresql+psycopg://u:p@localhost:5432/test"
    finally:
        del os.environ["AXENTRA_DATABASE_URL"]
