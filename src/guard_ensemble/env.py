import os

from guard_ensemble_core import runtime

TABLE_NAME = runtime.require_env("GUARD_ENSEMBLE_TABLE")

MIRROR_DATA_BUCKET = runtime.require_env("MIRROR_DATA_BUCKET")

MIRROR_DATA_PROFILE = os.getenv("MIRROR_DATA_PROFILE")

MIRROR_DATA_ACCESS_SECRET_ARN = os.getenv("MIRROR_DATA_ACCESS_SECRET_ARN")

MIRROR_RESEARCH_ID = runtime.require_env_int("MIRROR_RESEARCH_ID")

DEBUG = bool(os.getenv("DEBUG"))

if not (MIRROR_DATA_PROFILE or MIRROR_DATA_ACCESS_SECRET_ARN):
    raise runtime.ConfigError(
        "Missing required environment variable: expected one of 'MIRROR_DATA_PROFILE' or 'MIRROR_DATA_ACCESS_SECRET_ARN'"
    )
