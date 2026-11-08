Welcome to the vllm-ascend wiki!

## Performance

- [IQuest Q1 TP16 Baseline](IQuest-Q1-TP16-Baseline) — BF16, 512k context, 2×Ascend 950DT (accuracy + SLA sweep at 1k/32k/128k/500k input)
- [PD-Disaggregated Hybrid KV Cache (IQuest-Q1, 1P1D)](PD-Hybrid-KV-Optimization) — hybrid KV manager on 2×8 Ascend 950DT: 2.25k → 7.1k tok/s per NPU, plus the three vllm-ascend gaps it exposes
- [PD n67 Service Rebuild & SLA Benchmark (IQuest-Q1, 1P1D)](PD-n67-Service-Rebuild-and-SLA-Benchmark) — rebuilt PD + Mooncake on node7/node6 with the public API unchanged (new5:1999 proxy); instantiated vllm serve commands and first SLA auto-tune: 64k/1k c14, 100k/1k c9 (TTFT-bound)
