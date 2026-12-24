import hashlib
import os
from pathlib import Path

from guard_ensemble_core import runtime

from guard_ensemble.domains.config import PROMPTS_DIR

# Environment Variables

TABLE_NAME = runtime.require_env("GUARD_ENSEMBLE_TABLE")

MIRROR_DATA_BUCKET = runtime.require_env("MIRROR_DATA_BUCKET")

MIRROR_DATA_PROFILE = os.getenv("MIRROR_DATA_PROFILE")

MIRROR_DATA_ACCESS_SECRET_ARN = os.getenv("MIRROR_DATA_ACCESS_SECRET_ARN")

MIRROR_RESEARCH_ID = runtime.require_env_int("MIRROR_RESEARCH_ID")

BUCKET_DROP_DATA_BUCKET = runtime.require_env("BUCKET_DROP_DATA_BUCKET")

BUCKET_DROP_DATA_KEY_PREFIX = os.getenv("BUCKET_DROP_DATA_KEY_PREFIX") or "raw/studies/"

DEBUG = bool(os.getenv("DEBUG"))

if not (MIRROR_DATA_PROFILE or MIRROR_DATA_ACCESS_SECRET_ARN):
    raise runtime.ConfigError(
        "Missing required environment variable: expected one of 'MIRROR_DATA_PROFILE' or 'MIRROR_DATA_ACCESS_SECRET_ARN'"
    )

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
