import os


class ConfigError(Exception): ...


def require_env(name: str) -> str:
    try:
        return os.environ[name]
    except KeyError:
        raise ConfigError(f"Missing required environment variable: '{name}'") from None


def require_env_int(name: str) -> int:
    val = require_env(name)
    try:
        return int(val)
    except ValueError:
        raise ConfigError(f"Invalid environment variable: expected 'int', got '{val}")


TABLE_NAME = require_env("GUARD_ENSEMBLE_TABLE")

MIRROR_DATA_BUCKET = require_env("MIRROR_DATA_BUCKET")

MIRROR_DATA_PROFILE = os.getenv("MIRROR_DATA_PROFILE")

MIRROR_DATA_ACCESS_SECRET_ARN = os.getenv("MIRROR_DATA_ACCESS_SECRET_ARN")

MIRROR_RESEARCH_ID = require_env_int("MIRROR_RESEARCH_ID")

DEBUG = bool(os.getenv("DEBUG"))

if not (MIRROR_DATA_PROFILE or MIRROR_DATA_ACCESS_SECRET_ARN):
    raise ConfigError(
        "Missing required environment variable: expected one of 'MIRROR_DATA_PROFILE' or 'MIRROR_DATA_ACCESS_SECRET_ARN'"
    )
