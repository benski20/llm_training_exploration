# CPU-only baseline: the client server running the model alone (2026-12-04)

Question: does the encrypted path (client server + our GPU) beat the same client server running the open model by
itself, with no provider and no protocol?

Method: one c7i.8xlarge (32 vCPUs, 16 cores, Xeon 8488C, 61 GB; the client type of our AWS runs), llama.cpp
(commit in `aws/llama_cpp_commit.txt`, native build) and `llama-bench` on the Qwen2.5 Instruct GGUF files
(bartowski), prompt 512 tokens, 128 generated tokens, 2 repetitions, 16 and 32 threads; one 4,096-token prompt run
at 7B. Job: `deploy/aws/jobs/cpubaseline.sh`. One session, one machine.

| model | weights | CPU alone: answer tokens/s (16 / 32 threads) | CPU alone: prompt tokens/s (16 / 32) | encrypted path, measured earlier |
|---|---|---|---|---|
| 7B | 8-bit | 18.8 / 18.9 | 312 / 383 | 15.6-18.5 sustained (2026-12-03); 26.1 with the mask factory idle (2026-12-01) |
| 7B | 4-bit | 20.0 / 21.9 | 289 / 379 | |
| 14B | 8-bit | 9.8 / 9.5 | 148 / 177 | 15.4 with the mask factory idle, 9.0 with it running (2026-12-01) |
| 14B | 4-bit | 10.9 / 11.8 | 146 / 191 | |
| 32B | 8-bit | 4.4 / 4.2 | 62 / 74 | 7.67 (L40S, measurement-only preview, 2026-12-01) |
| 32B | 4-bit | 5.0 / 5.3 | 62 / 84 | |

Long prompt at 7B (8-bit): 4,096 tokens at 246 / 293 tokens/s, i.e. 14-17 s. The encrypted path took 124.5 s to
the first token on a 4,000-token prompt (2026-12-03).

Reading:

* At 7B the client server alone matches the encrypted path on answers and reads a long prompt about 8 times faster.
  The GPU adds nothing at this size.
* At 14B the encrypted path is ahead only while its mask factory is idle.
* At 32B the encrypted path is about 1.4 to 1.75 times faster on answers. Long prompts at 32B on the encrypted path
  are not measured.

Limits: the encrypted-path figures come from other days and other instances of the same type; llama.cpp's 8-bit
format is not our integer arithmetic, so this compares speed, not identical outputs; `llama-bench` measures the
model only (no sampling, no chat template); nothing above 32B was run.
