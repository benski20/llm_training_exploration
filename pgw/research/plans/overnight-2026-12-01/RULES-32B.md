# Phase 2 (2026-12-01, day): Qwen2.5-32B at speeds comparable to 7B. Rules for every agent

Read RULES.md in this directory first: every hard rule there still applies (privacy and integrity never
weakened, bit-identical answers, own worktree, commit trailers, no secrets, small targeted test runs, clean up
temporary files: run pytest with your own --basetemp=/dev/shm/<your-name>-pytest and delete that directory afterwards (never delete /tmp/pytest-of-root: other agents may be using it), the disk has about 7 GB free).

Where we are (measured live on AWS, us-east-2b, same zone, no placement group; details in
pgw/benchmarks/results/aws/20261201-useast2-7b/README.md and pgw/STATUS.md, last section):
- 7B, standard schedule (113 round trips per token), speculation off: 20.0 tokens/s = 49.9 ms per token
  (GPU 8.7 + network and lane 23.4 + client 18.5).
- 32B, standard schedule (257 round trips per token), speculation off, L40S + c8i.8xlarge: 5.17 tokens/s =
  193.6 ms per token = GPU 40.6 (158 us per trip) + lane 70.4 (0.274 ms per trip) + client 79.1 (0.308 ms per
  trip). Mask supply 5.8 slots/s on 16 threads against 5.2 needed: one stream only. First use 378 s.
- The fused schedule would halve the trips (129 at 32B) but tonight at 7B it decoded at 13.6 tokens/s: it is
  not on the native trip channel or decode driver, its masks are about 60 MB per slot at 7B and its mask supply
  is about one slot per 2-3 s.
- Striping gave nothing on AWS (latency-bound). Speculation pays only on copy-heavy text.

Target: 32B at 15-20 tokens/s (50-67 ms per token) with the client in the GPU's zone, no placement group.
Honest arithmetic: an L40S reads int8 weights at about 0.7 TB/s and a 32B token touches about 32 GB, so the
GPU alone is about 40 ms on that card; a faster card, fewer trips and a much cheaper client per trip are all
needed. Report every result against the three parts (GPU, lane, client) per token.

AWS facts: credentials `. /tmp/claude-0/-home-user-llm-training-exploration/ccb74ae1-1118-5730-a172-4d0053661708/scratchpad/aws/env.sh`
(never print, log, commit or copy the values; never put them on an instance). Tooling: pgw/deploy/aws (README).
Quota: 8 G-family vCPUs in total and 64 standard vCPUs in total, shared by all engineers. New: `g7e.2xlarge`
(one RTX PRO 6000 Blackwell, 96 GB, 8 vCPUs, 50 Gbit) is offered in us-east-2a/b/c and fits the G quota by
itself. A stopped t3.micro in the account is not ours. Every instance keeps its self-terminate watchdog and
our tags; terminate and clean up at the end and verify nothing remains.
