"""Row split: the layout shared by the providers and the client (``docs/sdk/row-split.md``).

``n`` providers each hold a contiguous slice of the **output rows** of every int8 weight: provider ``i`` holds
rows ``shard_bounds(m, n)[i]`` of an ``(m, n_in)`` weight and computes ``W8[rows_i] (x + r) mod 2^K`` for the
masked input every provider receives. The boundaries depend on ``(m, n)`` alone, so both sides derive the same
ones without exchanging them (the client still checks the sizes each provider announces against them).

The same function, with the same alignment, as :func:`pgw.service.tensor_parallel.shard_bounds` (several GPUs in
one provider) and ``shard_bounds`` in ``rust/pgw-fast/src/rowgroup.rs`` (the native client).
"""

from __future__ import annotations

from pgw.core.errors import ConfigError

__all__ = ["MAX_SHARDS", "ROW_SHARD_HEADER", "SHARD_ALIGN", "format_row_shard", "parse_row_shard", "shard_bounds"]

#: Boundaries are multiples of this when every shard can still get rows (the kernels pad rows to it).
SHARD_ALIGN = 16
#: Most providers of one row split.
MAX_SHARDS = 16
#: Request header a row-split client sends with every compute, stream and ``lane/open`` request: ``"i/n"``, the
#: shard it expects this provider to hold. A provider answers only when it is its own (``PGW_SERVICE_ROW_SHARD``).
ROW_SHARD_HEADER = "PGW-Row-Shard"


def shard_bounds(m: int, shards: int, align: int = SHARD_ALIGN) -> list[tuple[int, int]]:
    """Contiguous, balanced ``[m0, m1)`` output-row ranges covering ``0..m`` in order.

    Boundaries are multiples of ``align`` when ``m >= shards * align`` (else plain balanced cuts).

    Raises:
        ConfigError: ``shards`` outside ``1..MAX_SHARDS`` or ``m < shards`` (a shard would be empty).
    """
    if not 1 <= shards <= MAX_SHARDS:
        raise ConfigError(f"a row split has 1 to {MAX_SHARDS} shards, got {shards}")
    if m < shards:
        raise ConfigError(f"cannot split {m} output rows over {shards} shards")
    a = align if align > 0 and m >= shards * align else 1
    units = -(-m // a)
    cuts = [min(m, (units * j // shards) * a) for j in range(shards)] + [m]
    out = [(cuts[j], cuts[j + 1]) for j in range(shards)]
    if any(m1 <= m0 for m0, m1 in out):  # cannot happen with the rules above; keep the invariant explicit
        raise ConfigError(f"empty shard splitting {m} rows over {shards}")
    return out


def parse_row_shard(text: str | None) -> tuple[int, int]:
    """``"i/n"`` -> ``(i, n)`` with ``0 <= i < n <= MAX_SHARDS``; empty or ``None`` is ``(0, 1)`` (the whole model).

    Raises:
        ConfigError: anything else.
    """
    s = (text or "").strip()
    if not s:
        return 0, 1
    a, sep, b = s.partition("/")
    try:
        if not sep:
            raise ValueError
        i, n = int(a.strip()), int(b.strip())
    except ValueError:
        raise ConfigError(f"a row shard is 'i/n' (e.g. '0/2'), got {s[:32]!r}") from None
    if not (1 <= n <= MAX_SHARDS and 0 <= i < n):
        raise ConfigError(f"a row shard is 'i/n' with 0 <= i < n <= {MAX_SHARDS}, got {s[:32]!r}")
    return i, n


def format_row_shard(shard: tuple[int, int]) -> str:
    """``(i, n)`` -> ``"i/n"``."""
    return f"{int(shard[0])}/{int(shard[1])}"
