from collections.abc import Callable, Mapping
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
class Resolved[C]:
    content: C
    participant_code: str | None
    rows: tuple[Row, ...]


@final
@dataclass(frozen=True)
class Scored[C]:
    content: C
    participant_code: str | None
    verdicts: Mapping[RowId, Verdicts]


type State[C] = Synced | Unresolved | Rejected | Invalid | Resolved[C] | Scored[C]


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
    )


def map_scored[P: Props, C](
    refs: list[Ref[P, C]], verdicts: Mapping[RowId, Verdicts]
) -> list[Ref[P, C]]:
    return [with_state(r, apply_scored(r.state, verdicts)) for r in refs]
