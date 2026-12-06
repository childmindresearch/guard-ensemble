from guard_ensemble_core import runtime

from guard_ensemble import logger, pipeline
from guard_ensemble.llm import cache

MODEL_CACHE_BUCKET = runtime.require_env("MODEL_CACHE_BUCKET")


def main():
    logger.configure_logging()
    cache.sync_models(MODEL_CACHE_BUCKET)
    cache.pull(MODEL_CACHE_BUCKET)
    pipeline.run()


if __name__ == "__main__":
    main()
