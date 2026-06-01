import pytest


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip @pytest.mark.integration tests unless -m integration is requested."""
    marker_expr = config.getoption("-m")
    if marker_expr and "integration" in marker_expr:
        return
    skip_integration = pytest.mark.skip(reason="integration test (run with -m integration)")
    for item in items:
        if "integration" in item.keywords:
            item.add_marker(skip_integration)
