import hashlib
import os
from pathlib import Path

from guard_ensemble_core import runtime

from guard_ensemble.domains.config import PROMPTS_DIR

# Environment Variables

TABLE_NAME = runtime.require_env("GUARD_ENSEMBLE_TABLE")

DEBUG = bool(os.getenv("DEBUG"))

MAX_TEXT_CHARS = int(os.getenv("GUARD_ENSEMBLE_MAX_TEXT_CHARS", "12000"))

## Versions


def pipeline_version() -> str:
    return os.environ.get("GUARD_ENSEMBLE_VERSION", "unknown")


def prompts_version(prompts_dir: Path = PROMPTS_DIR) -> str:
    h = hashlib.sha256()
    for path in sorted(p for p in prompts_dir.rglob("*") if p.is_file()):
        rel = path.relative_to(prompts_dir)
        if rel.parts[0] == "kev":
            continue
        h.update(str(rel).encode())
        h.update(b"\0")
        h.update(path.read_bytes())
    return f"sha256:{h.hexdigest()}"
