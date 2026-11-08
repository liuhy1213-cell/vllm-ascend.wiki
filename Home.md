Welcome to the vllm-ascend wiki!

## Performance

- [IQuest Q1 TP16 Baseline](IQuest-Q1-TP16-Baseline) — BF16, 512k context, 2×Ascend 950DT (accuracy + SLA sweep at 1k/32k/128k/500k input)
- [PD-Disaggregated Hybrid KV Cache (IQuest-Q1, 1P1D)](PD-Hybrid-KV-Optimization) — hybrid KV manager on 2×8 Ascend 950DT: 2.25k → 7.1k tok/s per NPU, plus the three vllm-ascend gaps it exposes
- [KV-C8 Block-Outer Overlay (IQuest-Q1, single node)](KV-C8-Block-Outer-Overlay) — the block-outer mixed-page allocator the PD page promised: ×1.18 measured KV capacity (and the exact accounting for why it is not the paper ×1.24) at zero perf/accuracy cost; the four bring-up killers, the five-gate verification protocol, and the ops pitfalls worth re-reading before any engine restart
- [KV-C8 Overlay on the PD form (IQuest-Q1, 2-node 1P1D A/B)](KV-C8-Overlay-PD-Form-AB) — the same allocator end-to-end through Mooncake transfer + MTP: ×1.1786 capacity, accuracy trio green through the real P→D path, the singleton-draft grouping shatter and its fix, the transfer merge validated (and the −7.6% attribution falsified), and the one open item: a load-dependent C8 step-time slope specific to the PD decode side
- [PD n67 Service Rebuild & SLA Benchmark (IQuest-Q1, 1P1D)](PD-n67-Service-Rebuild-and-SLA-Benchmark) — rebuilt PD + Mooncake on node7/node6 with the public API unchanged (new5:1999 proxy); instantiated vllm serve commands and first SLA auto-tune: 64k/1k c14, 100k/1k c9 (TTFT-bound), re-validated on the restored new5/new6 backends
- [IQuest-Q1 PD Serving Runbook (prof stack)](IQuest-Q1-PD-Serving-Runbook) — how to bring up this 1P1D + Mooncake service from the archived engine version (`iquest-q1-pd-quant-prof` @ `72dedd23c`): code checkout, deploy dir, bring-up order, instantiated serve commands, verification checklist, plus the double-validated SLA auto-tune evidence (c14 @ 64k, c9 @ 100k) and re-run instructions
