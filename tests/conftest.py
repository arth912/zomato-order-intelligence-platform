import importlib
import pytest


def require(module: str):
    """Import a module or FAIL (not skip) so unimplemented Parts show up red."""
    try:
        return importlib.import_module(module)
    except Exception as exc:  # noqa: BLE001
        pytest.fail(f"module {module!r} not implemented yet: {exc}")


@pytest.fixture
def req():
    return require
