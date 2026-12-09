import os
import sys
from pathlib import Path

# Make `app` and `ml` importable (tests live in backend/tests).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Settings requires these at import time — provide safe test defaults BEFORE
# any app module is imported. Real values in backend/.env still win if present,
# but tests must never depend on them.
os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")
os.environ.setdefault("REDIS_URL", "redis://localhost:6379/0")
os.environ.setdefault("SECRET_KEY", "test-secret-key-not-for-production")

# Force the rule-based fallbacks: no LLM/network calls during unit tests.
os.environ.setdefault("OPENAI_API_KEY", "")
