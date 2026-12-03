"""Transport cost of a long prompt pass: its rows per trip as a few big blocks on the asyncio stream channel
(what a prompt of more than ``pipeline_blocks x max_multi_rows`` rows does without the lane split) against blocks
of at most the lane's ``max_multi_rows`` rows on the provider's TCP+TLS trip lane
(``TransformerModel.pipeline_lane_rows``).

The provider is the real service app with zero-cost stub kernels at Qwen2.5-7B shapes
(``wire_overhead_bench.py --serve``: TLS, the stream channel, the native trip lane), in another process on this
machine; the client is the SDK's client stack (``ComputeClient`` -> blocking stream lane -> ``LaneComputeClient``
with multi calls). One "pass" sends, for each of ``--layers`` layers, the four trips of a layer with ``--rows`` rows
(random bytes of the real sizes: 4 bytes x in-features up, 4 bytes x out-features down), each trip as its blocks at
once, as the engine's pipelined prompt trips do. No masking, no checks, no GPU: the bytes' journey only.

    PYTHONPATH=src python benchmarks/long_prompt_wire_bench.py --rows 1536 --layers 2 --repeat 3 \
        [--blocks 4] [--lane-rows 256] [--json out.json]

Prints wall seconds per layer, MB/s over both directions, the client's and the provider's CPU seconds per GB and
the calls each channel took. Numbers are for this machine (loopback: no network card, shared cores).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import wire_overhead_bench as wob  # noqa: E402


def _blocks(rows: int, n: int) -> list[tuple[int, int]]:
    return [(rows * j // n, rows * (j + 1) // n) for j in range(n) if rows * (j + 1) // n > rows * j // n]


async def _pass(client: Any, payloads: dict[str, bytes], rows: int, layers: int, nblocks: int,
                flight: int = 0) -> int:
    from pgw.wire.messages import ComputeItem, ComputeRequest

    moved = 0
    sem = asyncio.Semaphore(flight if flight > 0 else nblocks)

    async def send(r: Any) -> Any:
        async with sem:  # the engine keeps at most this many blocks of a trip in flight
            return await client.compute(r)

    for layer in range(layers):
        for kind, (m, n) in wob.SHAPES.items():
            body = memoryview(payloads[kind])
            reqs = [ComputeRequest(uuid.uuid4().hex, wob.FP, wob.RING,
                                   (ComputeItem(f"{layer % wob.LAYERS}.{kind}", b - a,
                                                bytes(body[4 * n * a:4 * n * b])),),
                                   deadline_ms=120_000) for a, b in _blocks(rows, nblocks)]
            await asyncio.gather(*(send(r) for r in reqs))
            moved += 4 * rows * (m + n)
    return moved


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def run(args: argparse.Namespace) -> dict[str, Any]:
    import numpy as np

    from pgw.wire.client import ClientConfig, ComputeClient
    from pgw.wire.service_lane import build_lane_client
    from pgw.wire.sync_stream import build_sync_stream_client

    os.environ["PGW_LANE_MULTI"] = "1"  # as the SDK sets it
    port, lane_port = _free_port(), _free_port()
    out: dict[str, Any] = {"rows": args.rows, "layers": args.layers, "shapes": "7b", "host_cpus": os.cpu_count()}
    with tempfile.TemporaryDirectory(dir=args.workdir) as td:
        ca_file = wob._make_tls(Path(td))[0]
        env = wob._variant_env("tuned", "uvloop")
        env.update(PGW_BENCH_TLS_DIR=td, PGW_BENCH_PRESET="7b", PGW_BENCH_SERVICE_LANE="tcp",
                   PGW_BENCH_LANE_PORT=str(lane_port), PGW_BENCH_STUB_ROWS=str(args.rows))
        proc = subprocess.Popen([sys.executable, str(HERE / "wire_overhead_bench.py"), "--serve", str(port)],  # noqa: S603
                                env=env, stderr=subprocess.DEVNULL)
        try:
            base = ComputeClient(ClientConfig(base_url=f"https://127.0.0.1:{port}", http2=False, stream=True,
                                              ca_file=ca_file, request_timeout_s=120.0))
            for _ in range(600):
                try:
                    if base._run_sync(base.ready()):
                        break
                except Exception:  # noqa: S110 - still starting
                    pass
                time.sleep(0.1)
            base.connect_sync(wob.FP, wob.RING)
            client = build_lane_client(build_sync_stream_client(base), transports=("tcp",), native=None,
                                       pool_wait_s=args.pool_wait_s)
            if not client.open_sync(wob.FP, wob.RING):
                raise SystemExit("the service granted no lane ticket")
            lane_rows = int(args.lane_rows or client.multi_item_rows() or 0)
            if lane_rows < 1:
                raise SystemExit("the lane serves no multi calls")
            out["lane_rows"] = lane_rows
            rng = np.random.default_rng(0)
            payloads = {k: rng.integers(0, 1 << 32, size=(args.rows, n), dtype=np.uint64).astype("<u4").tobytes()
                        for k, (_m, n) in wob.SHAPES.items()}
            stream_blocks = int(args.blocks)
            if args.rows <= stream_blocks * lane_rows:  # blocks too big for the lane, as a longer prompt's are
                stream_blocks = max(1, (args.rows - 1) // lane_rows)
            modes = {"stream_blocks": stream_blocks, "lane_blocks": max(int(args.blocks), -(-args.rows // lane_rows))}
            loop = asyncio.new_event_loop()
            try:
                for name, nb in modes.items():
                    flight = int(args.flight) if name == "lane_blocks" else 0
                    loop.run_until_complete(_pass(client, payloads, args.rows, 1, nb, flight))  # warm-up
                    best: dict[str, Any] | None = None
                    for _ in range(args.repeat):
                        st0 = (client.lane_stats.trips, client.lane_stats.fallbacks)
                        c0, s0 = sum(wob._proc_stat(os.getpid())), sum(wob._proc_stat(proc.pid))
                        t0 = time.perf_counter()
                        moved = loop.run_until_complete(_pass(client, payloads, args.rows, args.layers, nb, flight))
                        wall = time.perf_counter() - t0
                        c1, s1 = sum(wob._proc_stat(os.getpid())), sum(wob._proc_stat(proc.pid))
                        st1 = (client.lane_stats.trips, client.lane_stats.fallbacks)
                        gb = moved / 1e9
                        res = {"blocks_per_trip": nb, "rows_per_block": -(-args.rows // nb),
                               "s_per_layer": round(wall / args.layers, 4), "mb_per_s": round(moved / 1e6 / wall, 1),
                               "client_cpu_s_per_gb": round((c1 - c0) / gb, 3),
                               "provider_cpu_s_per_gb": round((s1 - s0) / gb, 3),
                               "lane_trips": st1[0] - st0[0],
                               "lane_fallbacks": st1[1] - st0[1],
                               "mb_per_layer": round(moved / 1e6 / args.layers, 1)}
                        if best is None or res["s_per_layer"] < best["s_per_layer"]:
                            best = res
                    out[name] = best
            finally:
                loop.close()
                client.close()
        finally:
            proc.kill()
            proc.wait(timeout=20)
    out["speedup"] = round(out["stream_blocks"]["s_per_layer"] / out["lane_blocks"]["s_per_layer"], 2)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--rows", type=int, default=1536, help="prompt rows per trip")
    ap.add_argument("--layers", type=int, default=2, help="layers per timed pass (4 trips each)")
    ap.add_argument("--blocks", type=int, default=4, help="blocks per trip without the lane split (the SDK: 4)")
    ap.add_argument("--lane-rows", type=int, default=0, help="rows per lane block (0: the ticket's max_multi_rows)")
    ap.add_argument("--pool-wait-s", type=float, default=0.01, help="wait for a free lane connection (the SDK: 0.01)")
    ap.add_argument("--flight", type=int, default=4, help="lane blocks of a trip in flight at once (the SDK: 4)")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--workdir", default=None, help="directory for the throwaway certificates")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    res = run(args)
    print(json.dumps(res, indent=2), flush=True)
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
