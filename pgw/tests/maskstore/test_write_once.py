"""Disk traffic of a segment's life (docs/sdk/scaling.md, "Mask stock (disk)"): the bytes of a segment are handed
to the kernel once when it is made (straight into its ``.part`` file, published by a rename: no staging copy, no
second encryption pass, no rewrite), once more when it is shredded with ``shred_zero_fill`` (the default), and
not at all when it is shredded without. Measured on a block device: 1.001 x, 1.001 x and 0.002 x the file size."""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from pgw.maskstore import MaskStore

from .conftest import ToyModel, write_segment

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="/proc/self/io")

SLOTS = 8000
#: sqlite pages, the journal, the counter file and the header rewrite of a crypto-erase: far below a segment
SLACK = 256 << 10


def _wchar() -> int:
    """Bytes this process passed to write-like system calls so far (every thread, the native writer's too)."""
    for line in Path("/proc/self/io").read_text().splitlines():
        if line.startswith("wchar:"):
            return int(line.split()[1])
    raise AssertionError("no wchar in /proc/self/io")


def _consume(store: MaskStore, model: ToyModel) -> None:
    from pgw.core import RING_K40_A12

    res = store.reserve(model.fingerprint, RING_K40_A12, SLOTS)
    res.close()  # every slot burned: the segment is fully consumed
    store.gc()
    assert store.wait_for_wipes(60)


@pytest.mark.parametrize("zero_fill", [True, False])
def test_a_segment_is_written_once_and_zero_filled_at_most_once(
        open_store: Callable[..., Any], model: ToyModel, zero_fill: bool) -> None:
    store = open_store(shred_zero_fill=zero_fill, allow_no_external_counter=True)
    w0 = _wchar()
    write_segment(store, model, SLOTS, chunk_slots=256, write_rows=500)
    made = _wchar() - w0
    files = list(store.root.rglob("*.pgwm"))
    assert len(files) == 1 and not list(store.root.rglob("*.part"))
    size = files[0].stat().st_size
    assert size > 8 * SLACK  # the bookkeeping is small against the segment
    assert size <= made <= size + SLACK, f"{made} bytes written for a {size}-byte segment"
    w1 = _wchar()
    _consume(store, model)
    shred = _wchar() - w1
    assert not list(store.root.rglob("*.pgwm")) and not list(store.root.rglob("*.shred"))
    if zero_fill:
        assert size - (64 << 10) <= shred <= size + SLACK  # the body once (zeros), the key header once (random)
    else:
        assert shred <= SLACK  # the crypto-erase of the key header only
    assert os.path.isdir(store.root)
