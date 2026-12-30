from collections.abc import Callable, Mapping
from collections.abc import Set as AbstractSet
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any, Literal, Protocol, final

from guard_ensemble_core.db import entities as S

from guard_ensemble.lifecycle.frame import Row, RowId, Verdicts

## Props


class Props(Protocol):
    @property
    def source(self) -> S.SourceName: ...
    @property
    def key(self) -> str: ...
    @property
    def etag(self) -> str: ...
    @property
    def last_modified(self) -> datetime: ...


## Diff


type Diff = Literal["new", "changed", "retry", "clean"]


## State


@final
@dataclass(frozen=True)
class Synced:
    """Diff showed no changes."""


@final
@dataclass(frozen=True)
class Unresolved:
    """Listed in bucket, not yet fetched."""


@final
@dataclass(frozen=True)
class Rejected:
    """Fetched or filtered out for a source-specific reason."""

    reason: str


@final
@dataclass(frozen=True)
class Invalid:
    """Body failed validation or has no usable text."""

    reason: str


@final
@dataclass(frozen=True)
class Deduplicated:
    """All rows were already assessed; no model dispatch needed."""

    n_skipped: int


@final
@dataclass(frozen=True)
class Oversized[C]:
    """All rows exceeded the model length limit; no dispatch needed."""

    content: C
    participant_code: str | None
    oversized_rows: tuple[Row, ...]
    n_skipped: int = 0


@final
@dataclass(frozen=True)
class Resolved[C]:
    content: C
    participant_code: str | None
    rows: tuple[Row, ...]
    n_skipped: int = 0
    oversized_rows: tuple[Row, ...] = ()


@final
@dataclass(frozen=True)
class Scored[C]:
    content: C
    participant_code: str | None
    verdicts: Mapping[RowId, Verdicts]
    n_skipped: int = 0
    oversized_rows: tuple[Row, ...] = ()


type State[C] = (
    Synced
    | Unresolved
    | Rejected
    | Invalid
    | Deduplicated
    | Oversized[C]
    | Resolved[C]
    | Scored[C]
)


## Ref


@dataclass(frozen=True)
class Ref[P: Props, C]:
    props: P
    prev: S.Source | None
    diff: Diff
    state: State[C]

    @property
    def key(self) -> str:
        return self.props.key

    @property
    def pending(self) -> bool:
        return self.diff != "clean"


## Operations


def _diff(props: Props, prev: S.Source | None, init_all: bool) -> Diff:
    if prev is None:
        return "new"
    if prev.etag != props.etag:
        return "changed"
    if prev.unresolved or init_all:
        return "retry"
    return "clean"


def into_ref[P: Props, C](props: P, prev: S.Source | None, init_all: bool) -> Ref[P, C]:
    diff = _diff(props, prev, init_all)
    return Ref(props, prev, diff, Synced() if diff == "clean" else Unresolved())


def pending_refs[P: Props, C](refs: list[Ref[P, C]]) -> list[Ref[P, C]]:
    return [r for r in refs if r.pending]


def with_state[P: Props, C](r: Ref[P, C], state: State[C]) -> Ref[P, C]:
    return replace(r, state=state)


## Resolve


def batch_resolve[P: Props, C](
    refs: list[Ref[P, C]],
    fetch: Callable[[Ref[P, C]], Rejected | Invalid | Resolved[C]],
    max_workers: int,
) -> list[Ref[P, C]]:
    pending = pending_refs(refs)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        states = dict(zip((r.key for r in pending), pool.map(fetch, pending)))
    return [with_state(r, states[r.key]) if r.pending else r for r in refs]


def skip_rows[P: Props, C](
    refs: list[Ref[P, C]], skip_ids: AbstractSet[RowId]
) -> list[Ref[P, C]]:
    out: list[Ref[P, C]] = []
    for r in refs:
        if not isinstance(r.state, Resolved):
            out.append(r)
            continue
        kept = tuple(row for row in r.state.rows if row.id not in skip_ids)
        skipped = r.state.n_skipped + (len(r.state.rows) - len(kept))
        if not kept:
            # NOTE: This branch only runs if `skip_rows` is called *after*
            #       `omit_oversized` in the state processing chain. The current
            #       pipeline always calls it beforehand, leaving this as a
            #       safeguard.
            if r.state.oversized_rows:
                out.append(
                    with_state(
                        r,
                        Oversized(
                            content=r.state.content,
                            participant_code=r.state.participant_code,
                            oversized_rows=r.state.oversized_rows,
                            n_skipped=skipped,
                        ),
                    )
                )
            else:
                out.append(with_state(r, Deduplicated(n_skipped=skipped)))
        elif skipped != r.state.n_skipped:
            out.append(with_state(r, replace(r.state, rows=kept, n_skipped=skipped)))
        else:
            out.append(r)
    return out


def omit_oversized[P: Props, C](
    refs: list[Ref[P, C]], max_chars: int
) -> list[Ref[P, C]]:
    out: list[Ref[P, C]] = []
    for r in refs:
        if not isinstance(r.state, Resolved):
            out.append(r)
            continue
        kept = tuple(row for row in r.state.rows if len(row.text) <= max_chars)
        found = tuple(row for row in r.state.rows if len(row.text) > max_chars)
        if not found:
            out.append(r)
            continue
        oversized = (*r.state.oversized_rows, *found)
        if not kept:
            out.append(
                with_state(
                    r,
                    Oversized(
                        content=r.state.content,
                        participant_code=r.state.participant_code,
                        oversized_rows=oversized,
                        n_skipped=r.state.n_skipped,
                    ),
                )
            )
        else:
            out.append(
                with_state(r, replace(r.state, rows=kept, oversized_rows=oversized))
            )
    return out


## Score


def keep_rows(refs: list[Ref[Any, Any]]) -> list[Row]:
    return [row for r in refs if isinstance(r.state, Resolved) for row in r.state.rows]


def apply_scored[C](state: State[C], verdicts: Mapping[RowId, Verdicts]) -> State[C]:
    if not isinstance(state, Resolved):
        return state
    ids = [r.id for r in state.rows]
    if not ids or any(i not in verdicts for i in ids):
        return state
    return Scored(
        content=state.content,
        participant_code=state.participant_code,
        verdicts={i: verdicts[i] for i in ids},
        n_skipped=state.n_skipped,
        oversized_rows=state.oversized_rows,
    )


def map_scored[P: Props, C](
    refs: list[Ref[P, C]], verdicts: Mapping[RowId, Verdicts]
) -> list[Ref[P, C]]:
    return [with_state(r, apply_scored(r.state, verdicts)) for r in refs]
