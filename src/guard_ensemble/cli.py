import subprocess

from guard_ensemble_core import runtime

from guard_ensemble import logger, pipeline

MODEL_CACHE_BUCKET = runtime.require_env("MODEL_CACHE_BUCKET")


def sync_models() -> None:
    subprocess.run(
        ["s5cmd", "sync", f"s3://{MODEL_CACHE_BUCKET}/models/*", "/models/"],
        check=True,
    )


def main():
    logger.configure_logging()
    sync_models()
    pipeline.run()


if __name__ == "__main__":
    main()
