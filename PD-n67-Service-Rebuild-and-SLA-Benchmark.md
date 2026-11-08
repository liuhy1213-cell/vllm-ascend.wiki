# PD n67 Service Rebuild & SLA Benchmark (IQuest-Q1, 1P1D)

The serving `-prof` prefill engine (new5) was displaced by a parallel session and the
public API went dark; per the "find two machines and bring the PD + Mooncake service
back up" directive it was rebuilt on node7/node6 with **the client-facing API kept
byte-identical** (same URL, model name, checkpoint). This page records the topology,
the fully instantiated startup commands, the proxy swap, and the first SLA auto-tune
benchmark that ran against the rebuilt stack.

- **Date**: 2026-11-08
- **Hardware**: node7 (10.222.39.253) = prefill, node6 (10.222.44.20) = decode, 8× Ascend 950DT each (TP8)
- **Serving**: vLLM-Ascend `v0.30.0-a5-openeuler`, worktree `vllm-ascend-prof`
  (branch `iquest-q1-pd-quant-prof`), Mooncake master + KV pool, MTP eagle depth 3,
  `FULL_DECODE_ONLY` ACL graph on decode
- **Model**: IQuest-Q1 served from the **W8A8C8-mxfp8** checkpoint (`--quantization ascend`);
  the bf16 tree is also mounted only to provide the MTP draft at `/models/IQuest-Q1/mtp`
- **API (unchanged)**: `http://10.222.34.63:1999/v1/chat/completions`, model `IQuest-Q1`
- **Load**: GSM8K-derived, 90% shared prefix, 1,024 output tokens, closed-loop concurrency
- **SLA (kit criteria)**: mean TTFT ≤ 4,000 ms **and** mean TPOT ≤ 25 ms

## 1. Topology

| Component | Host | Port | Container | Notes |
|---|---|---|---|---|
| Mooncake master | node7 / 10.222.39.253 | 50088 | iquest-pd-p-n67 | pool metadata / segments |
| **Prefill (P0)** | node7 / 10.222.39.253 | 7100 (KV :28010) | iquest-pd-p-n67 | eager + prefix caching + EP8 |
| **Decode (D0)** | node6 / 10.222.44.20 | 7100 (KV :29010) | iquest-pd-d-n67 | ACL graph + MTP depth 3 |
| **Proxy (only entry)** | new5 / 10.222.34.63 | 1999 | iquest-pd-p-prof | forwards to 39.253:7100 / 44.20:7100 |

KV connector on both sides: `MultiConnector` = `MooncakeHybridConnector` (realtime P→D)
+ `AscendStoreConnector` (backend mooncake, `lookup_rpc_port="0"`, `use_layerwise=false`).

## 2. Machines freed first

- node6: leftover `-opt` decode engine stopped via its own deploy dir (`start.sh stop decode`).
- **TP16 pair on node7+node8 stopped** (`q1-tp16-mtp-graph-20261107-node1/node2`, port 8005,
  512k ctx + MTP, zero traffic, idle): worker side first — its engine is the container's
  PID 1, so `kill` exits the container cleanly (Exited(0)) — then the master side.
  All 16 NPUs released; scripts/snapshot remain under `deploy/iquest-tp16-mtp/` and are restartable.

## 3. Startup commands (instantiated; exported from the live process cmdlines)

Order: master → decode → prefill → proxy. Containers are created once per host via
`bash container.sh p|d` (privileged, host network, 8 davinci devices, ATB_* env injected;
worktree → `/workspace`, deploy dir → `/pd`, checkpoints → `/models/...`).

### 3.1 mooncake_master (inside the node7 container)

```bash
mooncake_master --port 50088 \
  --eviction_high_watermark_ratio 0.9 \
  --eviction_ratio 0.1 \
  --default_kv_lease_ttl 11000 \
  > /pd/logs/mooncake/master.log 2>&1
```

With `mooncake/mooncake.json` (shared through SFS, both engines read the same file):

```json
{
    "metadata_server": "P2PHANDSHAKE",
    "protocol": "ascend",
    "device_name": "",
    "master_server_address": "10.222.39.253:50088",
    "global_segment_size": "24GB",
    "preferred_segment": false,
    "prefer_alloc_in_same_node": true
}
```

Each engine rank mounts a 24 GB segment → 16 ranks (P8+D8) = **384 GB** pool capacity.

### 3.2 decode (node6, kv_consumer)

```bash
/usr/local/python3.12.16/bin/vllm serve /models/IQuest-Q1-W8A8C8-mxfp8 \
  --host 10.222.44.20 --port 7100 \
  --served-model-name IQuest-Q1 \
  --quantization ascend \
  --tensor-parallel-size 8 \
  --max-model-len 131072 \
  --max-num-batched-tokens 1024 \
  --max-num-seqs 256 \
  --block-size 128 \
  --gpu-memory-utilization 0.94 \
  --kv-cache-memory 34359738368 \
  --no-enable-prefix-caching \
  --disable-hybrid-kv-cache-manager \
  --trust-remote-code \
  --reasoning-parser iquest_q1 --tool-call-parser iquest_q1 --enable-auto-tool-choice \
  --enable-expert-parallel \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_consumer","kv_port":29010,
      "engine_id":"1","kv_connector_extra_config":{"connectors":[
        {"kv_connector":"MooncakeHybridConnector","kv_role":"kv_consumer","kv_port":29010,
         "kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":8},"decode":{"dp_size":1,"tp_size":8}}},
        {"kv_connector":"AscendStoreConnector","kv_role":"kv_consumer",
         "kv_connector_extra_config":{"lookup_rpc_port":"0","backend":"mooncake","use_layerwise":false}}]}}' \
  --speculative-config '{"method":"eagle","model":"/models/IQuest-Q1/mtp","num_speculative_tokens":3}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY",
      "cudagraph_capture_sizes":[1,2,4,8,16,24,32,48,64,80,96,112,128,160,192,224,256,320,384,448,512,640,768,896,1024]}' \
  --async-scheduling \
  --additional-config '{"ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false},
      "enable_cpu_binding":true,"multistream_overlap_shared_expert":true,"recompute_scheduler_enable":true,
      "enable_fused_mc2":1,"enable_iquest_triton_qk_norm":1,"enable_fused_o_proj_ar":1}' \
  --profiler-config '{"profiler":"torch","torch_profiler_dir":"/pd/logs/profile","torch_profiler_with_stack":false}'
```

### 3.3 prefill (node7, kv_producer)

```bash
/usr/local/python3.12.16/bin/vllm serve /models/IQuest-Q1-W8A8C8-mxfp8 \
  --host 10.222.39.253 --port 7100 \
  --served-model-name IQuest-Q1 \
  --quantization ascend \
  --tensor-parallel-size 8 \
  --max-model-len 131072 \
  --max-num-batched-tokens 8192 \
  --max-num-seqs 32 \
  --block-size 128 \
  --gpu-memory-utilization 0.90 \
  --enable-prefix-caching \
  --disable-hybrid-kv-cache-manager \
  --enforce-eager \
  --trust-remote-code \
  --reasoning-parser iquest_q1 --tool-call-parser iquest_q1 --enable-auto-tool-choice \
  --enable-expert-parallel \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_port":28010,
      "engine_id":"0","kv_connector_extra_config":{"connectors":[
        {"kv_connector":"MooncakeHybridConnector","kv_role":"kv_producer","kv_port":28010,
         "kv_connector_extra_config":{"prefill":{"dp_size":1,"tp_size":8},"decode":{"dp_size":1,"tp_size":8}}},
        {"kv_connector":"AscendStoreConnector","kv_role":"kv_producer",
         "kv_connector_extra_config":{"lookup_rpc_port":"0","backend":"mooncake","use_layerwise":false}}]}}' \
  --additional-config '{"enable_fused_mc2":1,"enable_iquest_triton_qk_norm":1,"enable_fused_o_proj_ar":1}' \
  --profiler-config '{"profiler":"torch","torch_profiler_dir":"/pd/logs/profile","torch_profiler_with_stack":false}'
```

Parameter cheat sheet: P `max-num-batched-tokens 8192 / max-num-seqs 32` = prefill supply
knobs; D `--kv-cache-memory 32 GiB` yields room to the graph pool + MC2 buffers; prefix
caching on P only (pool acts as L2); P eager vs D ACL graph; MTP depth 3 (short-context
verdict; 64k-class loads prefer depth 5); `enable_fused_mc2 / iquest_triton_qk_norm /
fused_o_proj_ar` are independently revertible L3a/L5 switches; `--profiler-config` is a
`-prof` leftover and can be dropped for pure serving.

### 3.4 Bring-up verification

```bash
curl -s -o /dev/null -w '%{http_code}\n' http://10.222.39.253:7100/health   # P → 200
curl -s -o /dev/null -w '%{http_code}\n' http://10.222.44.20:7100/health   # D → 200
# master proof: 16 ranks × 24 GB segments, 16 clients
grep -a 'Master Admin Metrics' <deploy>/logs/mooncake/master.log | tail -1 \
  | grep -oE 'Mem Storage: [^|]*|Clients: [0-9]+'        # → 384.00 GB, Clients: 16
# connector proof (run tr on the host side, not inside the container)
ssh node7 'docker exec iquest-pd-p-n67 cat /proc/<pid>/cmdline' | tr '\0' '\n' | grep -E 'MultiConnector|kv_port'
```

Observed load times: decode ready in ~300 s, prefill ~170 s (cold start 600 s+).

## 4. Proxy swap (new5:1999 → node7/node6)

The proxy lives in the **old `-prof` container on new5** so the entry URL never changes.
Swap scripts are kept on SFS (`iquest-1p1d-2m-v0.30.0-mooncake-prof/swap_proxy_n67.sh`
+ `start_proxy_n67.sh`); the effective command:

```bash
exec /usr/local/python3.12.16/bin/python3 \
  /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
  --host 0.0.0.0 --port 1999 \
  --prefiller-hosts 10.222.39.253 --prefiller-ports 7100 \
  --decoder-hosts  10.222.44.20  --decoder-ports 7100 \
  >> /pd/logs/proxy/proxy-repoint-n67.log 2>&1
```

**Incident**: two stale old-args proxy processes were alive on the new5 host; killing by
container-namespace pids never landed. Correct approach — collect real pids on the host:

```bash
for p in $(pgrep -f "python3.*load_balance_proxy"); do kill -9 $p; done
ss -tlnp | grep ':1999'   # must be PORT-FREE before starting the new one
```

E2E proof: `POST /v1/chat/completions` → HTTP 200, answer `"2"`, 12.2 s cold first request.
Note: an external client (10.222.35.2) hammers 1999 continuously; `start.sh stop
prefill|decode` does **not** stop the proxy, so it will keep forwarding to dead backends
unless handled first.

## 5. SLA auto-tune benchmark (evalscope-sla-kit)

- Runner: `/mnt/sfs_turbo/work/chensq/tools/evalscope-sla-kit` (web UI `webapp.py`,
  project `iq-perf-2026-1108`), endpoint `10.222.34.63:1999`, model `IQuest-Q1`,
  tokenizer = the W8A8C8-mxfp8 tree.
- Cases: `gsm8k_{64k,100k}_1k_hit90pct_num8000` — ISL 65,536 / 102,400, OSL 1,024,
  90% shared prefix, 8,000-sample dataset, SLA mean-TTFT ≤ 4 s & mean-TPOT ≤ 25 ms.
- Flow: connection warm-up → prefix-warmup concurrency ladder (conc 1..64) → SLA
  auto-tune probes (concurrency 1→2→4→8→16, then bisect; closed-loop).
- Logs are stamped in container-UTC (8 h behind local).

### 5.0 Artifacts (all on SFS, shared mount)

| Artifact | Path (under `/mnt/sfs_turbo/work/chensq/tools/evalscope-sla-kit/`) |
|---|---|
| 64k raw run log | `logs/proj_iq-perf-2026-1108_181733391e85c_gsm8k_64k_1k_hit90pct_num8000_20261108_072241.log` |
| 100k raw run log | `logs/proj_iq-perf-2026-1108_181733391e85c_gsm8k_100k_1k_hit90pct_num8000_20261108_074808.log` |
| 64k merged summary | `results/gsm8k_64k_1k_hit90pct/20261108_072858/IQuest-Q1/performance_summary.txt` |
| 100k merged summary | `results/gsm8k_100k_1k_hit90pct/20261108_075312/IQuest-Q1/performance_summary.txt` |
| 64k dataset | `datasets/GSM8K-in65536-num8000-IQuest-Q1-W8A8C8-mxfp8-repeatRate0.9.prompts.txt` |
| 100k dataset | `datasets/GSM8K-in102400-num8000-IQuest-Q1-W8A8C8-mxfp8-repeatRate0.9.prompts.txt` |
| 64k prefix warmup file | `datasets/prefix-GSM8K-in58982-num1-IQuest-Q1-W8A8C8-mxfp8.prompts.txt` |
| 100k prefix warmup file | `datasets/prefix-GSM8K-in92160-num1-IQuest-Q1-W8A8C8-mxfp8.prompts.txt` |

Per-run HTML reports and per-request JSON/CSV live next to each `performance_summary.txt`
(same `results/.../IQuest-Q1/` directory).

### 64k/1k (probes 1→2→4→8→16✗→12→14→15✗; selected **c14**, 56/56)

| Conc | TTFT avg/p99 (ms) | TPOT avg (ms) | Output tok/s | SLA |
|---:|---|---:|---:|---|
| 1 | 844 / 849 | 5.95 | 148 | ✅ |
| 8 | 1,047 / 1,369 | 9.84 | 521 | ✅ |
| 12 | 1,891 / **8,539** | 10.34 | 594 | ✅ (p99 spiky) |
| **14** | **3,809 / 12,005** | **10.37** | **641** | **✅ selected** |
| 15 | 4,496 / 12,875 | 10.44 | 659 | ❌ TTFT |
| 16 | 5,774 / 12,480 | 10.50 | 695 | ❌ TTFT |

### 100k/1k (probes 1→2→4→8→16✗→12✗→10✗→9; selected **c9**, 36/36)

| Conc | TTFT avg/p99 (ms) | TPOT avg (ms) | Output tok/s | SLA |
|---:|---|---:|---:|---|
| 1 | 1,451 / 1,459 | 6.23 | 131 | ✅ |
| 8 | 2,642 / 8,156 | 10.62 | 442 | ✅ |
| **9** | **3,634 / 9,023** | **10.70** | **470** | **✅ selected** |
| 10 | 5,184 / 9,668 | 10.80 | 468 | ❌ TTFT |
| 12 | 8,497 / 12,894 | 10.67 | 413 | ❌ |
| 16 | 15,141 / 24,389 | 10.68 | 448 | ❌ |

### Findings

1. **TPOT has huge headroom** (5.9–10.8 ms everywhere, p99 ≤ 13.4 ms vs the 25 ms bar);
   **TTFT is the only binding constraint**. Failure mode: p99 blows up first (8–9 s
   spikes from c8+), then the mean crosses 4 s — prefill queueing on P, not a decode limit.
2. **Capacity scales ~linearly with ISL**: 64k → 100k (1.56× input) costs the SLA
   concurrency point 14 → 9 (−36%).
3. **MTP healthy**: accept rate 70–73%, 3.35–3.67 tok/iter at every pressure level.
4. **The 90% prefix hit does work, but the reported metric shows 0%**: c1 TTFT of
   844 ms @ 64k (raw prefill would need ~5 s+) and 1,451 ms @ 100k (~8.5 s) prove hits
   happen; `Cache Hit 0%` is a metric-reporting gap (cached_tokens not surfaced by the API).
5. **Stability**: 100% success at every probe, zero engine anomalies — the rebuilt stack
   passed its first real benchmark.

**Comparability caveat**: these are closed-loop concurrency numbers; the hybrid-KV
W4A4C8 result on new78 (~7,105 tok/s/NPU at open-loop rate 1.8) is not directly
comparable. Re-run with the kit's open-loop mode for like-for-like.

### 5.1 Independent re-validation on the restored `-prof` backends (round 2)

After n67 was handed back (17:07) and the proxy repointed to the restored
new5/new6 engines (P 10.222.34.63 / D 10.222.44.142, same engine `72dedd23c`,
live cmdlines verified), the same two cases were re-run — kit project
`iq-perf-2026-1108-opt_09454800429c0`, 17:46–18:39 local. Same SLA points
**c14 (64k) / c9 (100k)**, all metrics within run-to-run noise of round 1
(64k c14: TTFT 3,721/12,121 ms, TPOT 10.6, 626 tok/s; 100k c9: TTFT 3,552/8,458 ms,
TPOT 10.6, 473 tok/s; 536/536 requests ok). Full tables, findings and artifacts:
[IQuest-Q1 PD Serving Runbook §9](IQuest-Q1-PD-Serving-Runbook).

## 6. Pitfalls (new this round)

1. **Container pid ≠ host pid**: pids from `docker exec … pgrep` are useless for a host
   `kill`; collect real pids on the host with `pgrep -f "python3.*<pattern>"`.
2. **Engines started as `-m vllm.entrypoints.cli.main serve` don't match pgrep "vllm
   serve"** (no space form); match `bin/vllm serve` or `python3.*vllm`.
3. **Engine as container PID 1** (TP16 pair): killing it exits the container; stop the
   worker side before the master side.
4. **Host aliases don't resolve between machines** — orchestrate from the workstation.
5. **Copy deploy dirs with rsync excludes** (`logs/ prof/ bench/ *.log __pycache__`);
   plain `cp -a` chokes on GB-scale logs.

## 7. Ops quick reference

```bash
# health
curl -s -o /dev/null -w '%{http_code}\n' http://10.222.39.253:7100/health   # P
curl -s -o /dev/null -w '%{http_code}\n' http://10.222.44.20:7100/health   # D
# single-side restart (host-side; deploy dir on SFS)
ssh node6 "cd <deploy> && bash start.sh stop decode  && bash start.sh start decode"
ssh node7 "cd <deploy> && bash start.sh stop prefill && bash start.sh start prefill"
# proxy (independent of start.sh, runs on new5)
ssh new5  "bash /mnt/sfs_turbo/work/chensq/infer/iq-vllm-bf16/deploy/iquest-1p1d-2m-v0.30.0-mooncake-prof/swap_proxy_n67.sh"
# logs (SFS, survive container restarts)
#   engines: <deploy>/logs/{prefill,decode,mooncake}/…
#   proxy:   new5:/mnt/sfs_turbo/…/iquest-1p1d-2m-v0.30.0-mooncake-prof/logs/proxy/proxy-repoint-n67.log
```

Deploy dir: `/mnt/sfs_turbo/work/chensq/infer/iq-vllm-bf16/deploy/iquest-1p1d-2m-v0.30.0-mooncake-prof-n67`;
Chinese full report: `docs/PD_n67_服务重建与SLA压测报告_20261108.md` in the iq-vllm-bf16 workspace.
To re-create this service elsewhere, follow
[IQuest-Q1 PD Serving Runbook](IQuest-Q1-PD-Serving-Runbook) (engine version
archived as branch `iquest-q1-pd-quant-prof` @ `72dedd23c`).
