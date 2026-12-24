import tyro


def command() -> None:
    """Run the risk detection pipeline."""
    from guard_ensemble_core import runtime

    from guard_ensemble import logger, pipeline
    from guard_ensemble.llm import cache

    model_cache_bucket = runtime.require_env("MODEL_CACHE_BUCKET")
    logger.configure_logging()
    cache.sync_models(model_cache_bucket)
    cache.pull(model_cache_bucket)
    pipeline.run()


if __name__ == "__main__":
    tyro.cli(command)
