from collections.abc import Callable, Iterable, Iterator
from datetime import UTC, datetime

## Formatting


def iso_utc(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


## Processing


def chunk[T](xs: list[T], n: int):
    for i in range(0, len(xs), n):
        yield xs[i : i + n]


def safe_map[T, R, E: Exception](
    fn: Callable[[T], R],
    xs: Iterable[T],
    *,
    catch: type[E],
    on_error: Callable[[E, T], None],
) -> Iterator[R]:
    for x in xs:
        try:
            yield fn(x)
        except catch as e:
            on_error(e, x)
