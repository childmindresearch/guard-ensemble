import logging
import subprocess
import sys

from guard_ensemble_core import runtime

from guard_ensemble import pipeline

MODEL_CACHE_BUCKET = runtime.require_env("MODEL_CACHE_BUCKET")


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stderr,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    for noisy in ("botocore", "boto3", "urllib3", "s3transfer"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def sync_models() -> None:
    subprocess.run(
        ["s5cmd", "sync", f"s3://{MODEL_CACHE_BUCKET}/models/*", "/models/"],
        check=True,
    )


def main():
    configure_logging()
    sync_models()
    pipeline.run()


if __name__ == "__main__":
    main()
