import json
import math
import re
import time
from typing import Any, TypedDict

import polars as pl
import structlog
from guard_ensemble_core.types import (
    TIER_UNKNOWN,
    TIERS,
    DomainResult,
    GateScore,
    RatedTier,
)

from guard_ensemble.domains.config import (
    ESCALATION_FLAGS,
    GATE_THRESHOLD,
    LOGPROBS,
    MIN_TIER_MASS,
    MINIMUM_FLAGS,
    MODEL,
    RATING_MAX_TOKENS,
    TEMPERATURE,
    TIMING_VOCABULARY,
)
from guard_ensemble.domains.post_process import (
    ENTRY_TIER_SCHEMA,
    effective_tiers,
    entry_tier,
    tier_names,
)
from guard_ensemble.domains.prompts import DomainPrompts, render
from guard_ensemble.llm import runner
from guard_ensemble.llm.lib import create_messages

logger = structlog.stdlib.get_logger()

## Model calls


def chat(stage: str, prompts: list[str], **sampling) -> list[dict]:
    if not prompts:
        return []
    started = time.monotonic()
    completions = runner.chat(
        MODEL,
        create_messages(prompts),
        chat_template_kwargs={"enable_thinking": False},
        **sampling,
    )

    logger.info(
        "DOMAIN_STAGE_COMPLETED",
        message=f"'{stage}' domain stage completed",
        num_prompts=len(prompts),
        duration_s=time.monotonic() - started,
    )

    return [choices[0] for choices in completions]


def rating_schema(criterion_tiers: dict[str, str]) -> dict:
    """Decoding is constrained to this schema (vLLM structured outputs): valid
    JSON, these fields in this order, enum values only. The prompt's output
    schema (prompts/_shared/output_schema.txt) describes the same fields."""
    return {
        "type": "object",
        "properties": {
            "domain": {"type": "string", "maxLength": 60},
            "criterion": {"enum": list(criterion_tiers)},
            "quotes": {
                "type": "array",
                "items": {"type": "string", "maxLength": 200},
                "maxItems": 2,
            },
            "tier": {"enum": list(TIERS)},
            "timing": {"enum": list(TIMING_VOCABULARY)},
            "flags": {
                "type": "array",
                "items": {"enum": [*ESCALATION_FLAGS, *MINIMUM_FLAGS]},
                "maxItems": len(ESCALATION_FLAGS) + len(MINIMUM_FLAGS),
            },
        },
        "required": ["domain", "criterion", "quotes", "tier", "timing", "flags"],
        "additionalProperties": False,
    }


## Tier probabilities
#
# A completion's "logprobs" is one dict per generated token: the top LOGPROBS
# candidate tokens and their log probabilities at that step.


def tier_distribution(step: dict[str, float]) -> tuple[dict[str, float], float]:
    mass_per_tier = dict.fromkeys(TIERS, 0.0)
    for token, logprob in step.items():
        word = token.strip().strip(':"').strip().lower()
        if word in mass_per_tier:
            mass_per_tier[word] += math.exp(logprob)
    mass = sum(mass_per_tier.values())
    probs = {tier: p / mass for tier, p in mass_per_tier.items()} if mass else {}
    return probs, mass


def first_tier_distribution(steps: list[dict[str, float]]) -> dict[str, float]:
    for step in steps:
        probs, mass = tier_distribution(step)
        if mass >= MIN_TIER_MASS:
            return probs
    return {}


def gate_distribution(completion: dict) -> tuple[dict[str, float], float]:
    steps = completion.get("logprobs") or [{}]
    return tier_distribution(steps[0])


_TIER_KEY_RE = re.compile(r'"tier"\s*:\s*"?\s*$')


def rating_distribution(completion: dict) -> dict[str, float]:
    """The tier distribution where the model writes the tier value: the step
    right after `"tier": "`, found by replaying the chosen (highest probability)
    token of each step. Under the grammar that step allows only tier words.
    Falls back to the first step dominated by tier words; {} if there is none."""
    steps = completion.get("logprobs") or []
    written = ""
    for step in steps:
        if step and _TIER_KEY_RE.search(written):
            probs, mass = tier_distribution(step)
            if mass >= MIN_TIER_MASS:
                return probs
            break
        written += max(step, key=step.get) if step else ""
    return first_tier_distribution(steps)


## Gate stage


def gate_passes(probs: dict[str, float], mass: float) -> bool:
    return mass < MIN_TIER_MASS or probs["yellow"] + probs["red"] >= GATE_THRESHOLD


def chunked(items: list, size: int) -> list[list]:
    return [items[start : start + size] for start in range(0, len(items), size)]


type GateScores = dict[str, GateScore]


def run_gate(
    rows: list[dict[str, Any]], prompts: DomainPrompts
) -> tuple[list[GateScores], dict[str, list[int]]]:
    keys = list(prompts)
    if not rows:
        return [], {key: [] for key in keys}
    completions = chat(
        "gate",
        [render(prompts[key].gate, row) for key in keys for row in rows],
        temperature=0,
        max_tokens=1,
        logprobs=LOGPROBS,
    )
    row_scores: list[GateScores] = [{} for _ in rows]
    to_rate: dict[str, list[int]] = {key: [] for key in keys}
    for key, domain_completions in zip(keys, chunked(completions, len(rows))):
        for index, completion in enumerate(domain_completions):
            probs, mass = gate_distribution(completion)
            row_scores[index][key] = GateScore(tier_probs=probs, tier_mass=mass)
            if gate_passes(probs, mass):
                to_rate[key].append(index)
    return row_scores, to_rate


## Rating stage


class Rating(TypedDict):
    """The fields the model wrote, after parsing. ``DomainResult`` minus the
    probabilities."""

    tier: RatedTier
    timing: str | None
    flags: list[str]
    criterion: str | None
    quotes: list[str]


def parse_rating(text: str, criterion_tiers: dict[str, str]) -> tuple[Rating, list[str]]:
    try:
        rating = json.loads(text)
    except ValueError as exc:
        unknown: Rating = {
            "tier": TIER_UNKNOWN,
            "timing": None,
            "flags": [],
            "criterion": None,
            "quotes": [],
        }
        return unknown, [f"json: {exc}"]

    errors: list[str] = []
    model_tier = rating.get("tier")
    criterion = rating.get("criterion")
    criterion_name = criterion if criterion else "<null>"
    criterion_tier = (
        criterion_tiers.get(criterion, TIER_UNKNOWN) if criterion else TIER_UNKNOWN
    )
    if criterion_tier == TIER_UNKNOWN:
        errors.append(f"unknown_criterion: {criterion_name!r}")
    elif criterion_tier != model_tier:
        errors.append(
            f"tier_mismatch: model tier {model_tier!r}, "
            f"but criterion {criterion_name!r} is {criterion_tier}"
        )
    quotes = [quote for quote in rating.get("quotes", []) if quote]
    fields: Rating = {
        "tier": model_tier,
        "timing": rating.get("timing"),
        "flags": rating.get("flags", []),
        "criterion": criterion,
        "quotes": quotes,
    }
    return fields, errors


def rated_result(
    completion: dict, criterion_tiers: dict[str, str]
) -> tuple[DomainResult, list[str]]:
    fields, errors = parse_rating(completion["text"], criterion_tiers)
    probs = rating_distribution(completion)
    result = DomainResult(
        tier=fields["tier"],
        tier_probs=probs,
        confidence=probs.get(fields["tier"]),
        scored=True,
        timing=fields["timing"],
        flags=fields["flags"],
        criterion=fields["criterion"],
        quotes=fields["quotes"],
    )
    return result, errors


def unscored_result(gate_score: GateScore) -> DomainResult:
    probs = gate_score.tier_probs
    return DomainResult(
        tier="green",
        tier_probs=probs,
        confidence=probs.get("green"),
        scored=False,
        timing=None,
        flags=[],
        criterion=None,
        quotes=[],
    )


def run_rating(
    rows: list[dict[str, Any]],
    prompts: DomainPrompts,
    to_rate: dict[str, list[int]],
) -> tuple[list[dict[str, DomainResult]], list[dict], list[list[str]]]:
    rated: list[dict[str, DomainResult]] = [{} for _ in rows]
    raw: list[dict] = [{} for _ in rows]
    errors: list[list[str]] = [[] for _ in rows]
    for key, prompt in prompts.items():
        indices = to_rate[key]
        completions = chat(
            f"rating {key}",
            [render(prompt.rating, rows[index]) for index in indices],
            temperature=TEMPERATURE,
            max_tokens=RATING_MAX_TOKENS,
            logprobs=LOGPROBS,
            json_schema=rating_schema(prompt.criterion_tiers),
        )
        for index, completion in zip(indices, completions):
            result, domain_errors = rated_result(completion, prompt.criterion_tiers)
            rated[index][key] = result
            raw[index][key] = completion["text"]
            errors[index] += [f"{key}: {error}" for error in domain_errors]
    return rated, raw, errors


def run(
    df: pl.DataFrame, prompts: DomainPrompts, validate=False
) -> tuple[pl.DataFrame, pl.DataFrame]:
    if validate:
        logger.warning(
            "DOMAIN_VALIDATION_SKIPPED",
            message="Domain model input validation is TBD",
        )

    rows = df.to_dicts()

    runner.load(MODEL)

    started = time.monotonic()

    scores, to_rate = run_gate(rows, prompts)
    rated, raw, errors = run_rating(rows, prompts, to_rate)

    logger.info(
        "DOMAIN_MODEL_COMPLETED",
        message="Domain model task completed",
        num_submitted=len(rows) * len(prompts),
        num_rated=sum(len(v) for v in to_rate.values()),
        duration_s=time.monotonic() - started,
    )

    results: list[dict[str, DomainResult]] = [
        {
            key: rated[index][key]
            if key in rated[index]
            else unscored_result(scores[index][key])
            for key in prompts
        }
        for index in range(len(rows))
    ]
    incomplete = [
        any(result.tier == TIER_UNKNOWN for result in row.values())
        for row in results
    ]
    cp_errors = [";".join(row) for row in errors]
    effective = [effective_tiers(row_results) for row_results in results]
    tiers = [
        entry_tier(row_effective, row_results, row_incomplete, row.get("age"))
        for row, row_effective, row_results, row_incomplete in zip(
            rows, effective, results, incomplete
        )
    ]

    raw_keys = sorted({k for d in raw for k in d})
    raw_dtype = pl.Struct({k: pl.String for k in raw_keys})

    def dumped(rows_: list[dict[str, GateScore]] | list[dict[str, DomainResult]]):
        return [{k: v.model_dump() for k, v in row_.items()} for row_ in rows_]

    tiers_dtype = pl.Struct({key: pl.String for key in prompts})

    out = df.with_columns(
        pl.Series(dumped(scores)).alias("gate_scores"),
        pl.Series(dumped(results)).alias("domain_results"),
        pl.Series([tier_names(e) for e in effective], dtype=tiers_dtype).alias(
            "domain_tiers"
        ),
        pl.Series(incomplete).alias("domain_incomplete"),
        pl.Series(cp_errors).alias("custom_prompt_errors"),
        pl.Series(raw, dtype=raw_dtype).alias("domain_raw"),
        pl.lit(True).alias("domain_success"),
    ).hstack(pl.from_dicts(tiers, schema=ENTRY_TIER_SCHEMA))

    return out, df.clone().clear()
