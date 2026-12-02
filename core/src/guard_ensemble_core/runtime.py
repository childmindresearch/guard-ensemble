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
