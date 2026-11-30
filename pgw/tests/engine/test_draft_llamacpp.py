"""LlamaCppDrafter: determinism, incremental KV reuse == from scratch, sha256 pin.

Skipped unless llama-cpp-python is installed and the pinned GGUF is available (``PGW_DRAFT_GGUF``,
or ``qwen2.5-0.5b-instruct-q8_0.gguf`` under ``PGW_GGUF_DIR``).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from pgw.core.errors import ConfigError
from pgw.engine.draft_llamacpp import Q8_0_SHA256, LlamaCppDrafter

pytest.importorskip("llama_cpp")

_GGUF = Path(os.environ.get("PGW_DRAFT_GGUF")
             or Path(os.environ.get("PGW_GGUF_DIR", ".")) / "qwen2.5-0.5b-instruct-q8_0.gguf")
pytestmark = pytest.mark.skipif(not _GGUF.is_file(), reason="draft GGUF not available (set PGW_DRAFT_GGUF)")

# "<|im_start|>user\nWrite a haiku about the sea.<|im_end|>\n<|im_start|>assistant\n" in Qwen2.5 ids,
# followed by plain ids so the context is long enough to span several llama.cpp batches.
_PROMPT = [151644, 872, 198, 7985, 264, 6386, 38242, 911, 279, 9396, 13, 151645, 198, 151644, 77091, 198]
_LONG = _PROMPT + [(i * 7919) % 30000 + 100 for i in range(300)]


@pytest.fixture(scope="module")
def drafter() -> LlamaCppDrafter:
    d = LlamaCppDrafter.from_file(_GGUF, n_threads=2, n_ctx=1024, n_batch=128, vocab_limit=151665, tree_width=2)
    yield d
    d.close()


def test_propose_is_deterministic(drafter: LlamaCppDrafter) -> None:
    drafter.reset()
    a = drafter.propose(_LONG, 6)
    drafter.reset()
    b = drafter.propose(_LONG, 6)
    assert a == b and len(a) == 6
    assert all(0 <= t < 151665 for t in a)
    assert drafter.propose(_LONG, 6) == a  # same context again, served from the cache


def test_incremental_matches_from_scratch(drafter: LlamaCppDrafter) -> None:
    drafter.reset()
    ctx = list(_PROMPT)
    inc: list[list[int]] = []
    for step in range(6):
        p = drafter.propose(ctx, 4)
        inc.append(p)
        # accept a prefix of the proposal, then a "target" correction token
        ctx += [*p[:step % 4], step * 131 % 5000 + 200]
    ctx = list(_PROMPT)
    for step in range(6):
        drafter.reset()
        assert drafter.propose(ctx, 4) == inc[step]
        ctx += [*inc[step][:step % 4], step * 131 % 5000 + 200]


def test_cache_tracks_context(drafter: LlamaCppDrafter) -> None:
    drafter.reset()
    p = drafter.propose(_PROMPT, 3)
    assert drafter.cached_ids == _PROMPT + p[:2]
    drafter.advance(_PROMPT[:5])
    assert drafter.cached_ids == _PROMPT[:5]


def test_context_longer_than_n_ctx_slides(drafter: LlamaCppDrafter) -> None:
    drafter.reset()
    ctx = [(i * 104729) % 30000 + 100 for i in range(1500)]
    p = drafter.propose(ctx, 4)
    assert len(p) == 4 and len(drafter.cached_ids) <= drafter.n_ctx


def test_tree_width_one_is_the_chain(drafter: LlamaCppDrafter) -> None:
    drafter.reset()
    chain = drafter.propose(_PROMPT, 4)
    drafter.reset()
    tree = drafter.propose_tree(_PROMPT, 2, 4)
    assert len(tree) == 8
    assert tree[0] == (-1, chain[0])  # the top-1 branch starts with the greedy token
    branch0 = [tree[0][1]] + [t for i, (par, t) in enumerate(tree) if i >= 2 and i % 2 == 0]
    assert branch0 == chain
    assert drafter.propose(_PROMPT, 4) == chain  # side branches left no trace in the cache


def test_bad_token_rejected(drafter: LlamaCppDrafter) -> None:
    with pytest.raises(ConfigError):
        drafter.propose([1, 2, 10**7], 2)


def test_pin_refuses_wrong_file(tmp_path: Path) -> None:
    fake = tmp_path / "qwen2.5-0.5b-instruct-q8_0.gguf"
    fake.write_bytes(b"GGUF" + b"\0" * 64)
    with pytest.raises(ConfigError, match="sha256"):
        LlamaCppDrafter.from_file(fake, n_threads=1, n_ctx=64)
    with pytest.raises(ConfigError, match="sha256"):
        LlamaCppDrafter.from_file(_GGUF, n_threads=1, n_ctx=64, expected_sha256="0" * 64)
    assert Q8_0_SHA256 != "0" * 64
