from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from huggingface_hub import HfApi


@pytest.fixture
def model_info(monkeypatch):
    lookup = Mock(return_value=SimpleNamespace(sha="c" * 40))
    monkeypatch.setattr(HfApi, "model_info", lookup)
    return lookup
