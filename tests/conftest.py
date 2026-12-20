import os

# Tests run on in-process stand-ins; set before any module reads the environment.
os.environ.setdefault("APP_ENV", "test")   # unset means production, which refuses these stand-ins
os.environ.setdefault("CHECKPOINT_BACKEND", "memory")
os.environ.setdefault("IDENTITY_PROVIDER", "simulated")
os.environ.setdefault("AGENT_BACKEND", "simulated")
# The suite describes the default: the question-scope gate on auto, which observes on the undescribed demo catalog. A shell that exports another mode must not change it.
os.environ.pop("QUESTION_SCOPE", None)
os.environ.pop("QUESTION_SCOPE_MODEL", None)

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _own_shared_store(monkeypatch):
    """Each test gets its own default store, and no STATE_STORE from the shell: counts left by one test must not
    decide another. Objects built at import (main.TEAM_BUDGETS) keep the store they were given."""
    import shared_state

    monkeypatch.delenv("STATE_STORE", raising=False)
    monkeypatch.setattr(shared_state, "_configured", None)
