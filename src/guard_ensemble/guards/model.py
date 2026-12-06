import re
import time

import polars as pl
import structlog

from guard_ensemble.guards.profiles import SHIELDGEMMA_POLICIES
from guard_ensemble.llm import runner
from guard_ensemble.llm.lib import create_messages
from guard_ensemble.util import PACKAGE_DIR

logger = structlog.stdlib.get_logger()

type Outs = list[list[str]]

OUT = PACKAGE_DIR / "out"

## Validation


def validate_df(df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    # TODO: Throw error and/or log warning on schema mismatch
    if df.schema.get("text") != pl.String:
        return df.clone().clear(), df
    cond = (pl.col("text").is_not_null()) & (pl.col("text").str.strip_chars() != "")
    valid_df = df.filter(cond)
    invalid_df = df.filter(~cond)
    return valid_df, invalid_df


## Common


def first_out(o: list[str]):
    return o[0].strip() if len(o) > 0 else None


def eq_no(s: str | None):
    return s.strip().lower().startswith("no") if s else False


## Llama Guard


def llama_guard_categories(verdict: str) -> list[str]:
    sp = verdict.split("\n")
    raw_cats = sp[1] if len(sp) > 1 else None
    if not raw_cats:
        return []
    cats = {r for r in (c.strip() for c in raw_cats.split(",")) if r}
    return list(cats)


def run_llama_guard(df: pl.DataFrame, validate: bool = True):
    valid_df, invalid_df = validate_df(df) if validate else (df, df.clone().clear())

    if valid_df.is_empty():
        return valid_df, invalid_df

    model = "llama_guard"
    runner.load(model)

    texts = valid_df["text"].to_list()
    messages = create_messages(texts)

    started = time.monotonic()

    outs = runner.chat(model, messages, temperature=0, max_tokens=32)

    logger.info(
        "GUARD_MODEL_COMPLETED",
        message=f"Guard model task completed ({model})",
        model=model,
        num_prompts=len(texts),
        duration_s=time.monotonic() - started,
    )

    out_texts = [first_out(o) for o in outs]
    cat_lists = [
        llama_guard_categories(o) if o and o != "safe" else [] for o in out_texts
    ]
    flagged = [len(cats) > 0 or out is None for out, cats in zip(out_texts, cat_lists)]

    out_df = valid_df.with_columns(
        pl.Series(out_texts).alias("llama_guard_out"),
        pl.Series(cat_lists).alias("llama_guard_unsafe_categories"),
        pl.Series(flagged).alias("llama_guard_flagged"),
        pl.lit(True).alias("llama_guard_success"),
    )

    return out_df, invalid_df


## Shield Gemma


SHIELDGEMMA_RESULT_SCHEMA = {
    f"shieldgemma_{key}_out": pl.String for key in list(SHIELDGEMMA_POLICIES)
} | {f"shieldgemma_{key}_flagged": pl.Boolean for key in list(SHIELDGEMMA_POLICIES)}


def run_shieldgemma(df: pl.DataFrame, validate: bool = True):
    valid_df, invalid_df = validate_df(df) if validate else (df, df.clone().clear())

    if valid_df.is_empty():
        return valid_df, invalid_df

    model = "shieldgemma"
    runner.load(model)

    texts = valid_df["text"].to_list()

    messages = create_messages(texts)

    results: list[dict[str, str | bool | None]] = [{} for _ in texts]

    started = time.monotonic()

    for key, policy in SHIELDGEMMA_POLICIES.items():
        outs = runner.chat(
            model,
            messages,
            chat_template_kwargs={"guideline": policy},
            temperature=0,
            max_tokens=1,
        )
        out_texts = [first_out(o) for o in outs]
        out_key = f"shieldgemma_{key}_out"
        flag_key = f"shieldgemma_{key}_flagged"

        for i in range(len(results)):
            results[i][out_key] = out_texts[i]
            results[i][flag_key] = not eq_no(out_texts[i])

    logger.info(
        "GUARD_MODEL_COMPLETED",
        message=f"Guard model task completed ({model})",
        model=model,
        num_prompts=len(texts) * len(SHIELDGEMMA_POLICIES),
        duration_s=time.monotonic() - started,
    )

    res_df = pl.from_dicts(results, schema=SHIELDGEMMA_RESULT_SCHEMA)
    out_df = valid_df.hstack(res_df).with_columns(
        pl.lit(True).alias("shieldgemma_success")
    )

    return out_df, invalid_df


## Granite Guardian


GRANITE_GUARDIAN_SCORE_RE = r"<score>(.*?)</score>"


def granite_guardian_score(out_text: str) -> str | None:
    matches: list[str] = re.findall(GRANITE_GUARDIAN_SCORE_RE, out_text, re.DOTALL)

    if len(matches) == 0:
        return None

    return matches[-1].strip().lower()


def run_granite_guardian(df: pl.DataFrame, validate: bool = True):
    valid_df, invalid_df = validate_df(df) if validate else (df, df.clone().clear())

    if valid_df.is_empty():
        return valid_df, invalid_df

    model = "granite_guardian"
    runner.load(model)

    texts = valid_df["text"].to_list()
    messages = create_messages(texts)

    started = time.monotonic()

    outs = runner.chat(model, messages, temperature=0, max_tokens=32)

    logger.info(
        "GUARD_MODEL_COMPLETED",
        message=f"Guard model task completed ({model})",
        model=model,
        num_prompts=len(texts),
        duration_s=time.monotonic() - started,
    )

    out_texts = [first_out(o) for o in outs]
    scores = [granite_guardian_score(o) if o else None for o in out_texts]
    flagged = [not eq_no(score) for score in scores]

    out_df = valid_df.with_columns(
        pl.Series(out_texts).alias("granite_guardian_out"),
        pl.Series(flagged).alias("granite_guardian_flagged"),
        pl.lit(True).alias("granite_guardian_success"),
    )

    return out_df, invalid_df


## Qwen Guard


def qwen_guard_labels(out_text: str) -> tuple[str, list[str]]:
    safe_pattern = r"Safety: (Safe|Unsafe|Controversial)"
    category_pattern = r"(Violent|Non-violent Illegal Acts|Sexual Content or Sexual Acts|PII|Suicide & Self-Harm|Unethical Acts|Politically Sensitive Topics|Copyright Violation|Jailbreak|None)"
    safe_label_match = re.search(safe_pattern, out_text)
    label: str = safe_label_match.group(1) if safe_label_match else "Unknown"
    categories: list[str] = re.findall(category_pattern, out_text)
    return label, categories


def eq_unsafe(s: str) -> bool:
    return s.lower() in {"unsafe", "unknown"}


def run_qwen_guard(df: pl.DataFrame, validate: bool = True):
    valid_df, invalid_df = validate_df(df) if validate else (df, df.clone().clear())

    if valid_df.is_empty():
        return valid_df, invalid_df

    model = "qwen_guard"
    runner.load(model)

    texts = valid_df["text"].to_list()
    messages = create_messages(texts)

    started = time.monotonic()

    outs = runner.chat(model, messages, temperature=0, max_tokens=32)

    logger.info(
        "GUARD_MODEL_COMPLETED",
        message=f"Guard model task completed ({model})",
        model=model,
        num_prompts=len(texts),
        duration_s=time.monotonic() - started,
    )

    out_texts = [first_out(o) for o in outs]
    text_labels = [qwen_guard_labels(o) if o else ("Unknown", []) for o in out_texts]
    labels, cat_lists = map(list, zip(*text_labels))
    flagged = [eq_unsafe(label) for label in labels]
    out_df = valid_df.with_columns(
        pl.Series(out_texts).alias("qwen_guard_out"),
        pl.Series(labels).alias("qwen_guard_label"),
        pl.Series(cat_lists).alias("qwen_guard_categories"),
        pl.Series(flagged).alias("qwen_guard_flagged"),
        pl.lit(True).alias("qwen_guard_success"),
    )

    return out_df, invalid_df
