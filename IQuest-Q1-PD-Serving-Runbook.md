# IQuest-Q1 PD Serving Runbook (1P1D + Mooncake, prof stack)

How to bring up IQuest-Q1 as a PD-disaggregated (1 prefill + 1 decode) service with
Mooncake realtime KV transfer + KV pool, using the archived, SLA-validated engine
version. This exact stack served the benchmark in
[PD n67 Service Rebuild & SLA Benchmark](PD-n67-Service-Rebuild-and-SLA-Benchmark).

## 0. Version pin

| Component | Value |
|---|---|
| Engine code | `git@github.com:liuhy1213-cell/vllm-ascend.git`, branch **`iquest-q1-pd-quant-prof`**, commit **`72dedd23c`** (2026-11-08) |
| What's in it | wide-vocab sampling fix (topk-prefix mask, `275b3c7fd`), sink GEMV chain + single Triton sink kernel (`64faf5032`/`d40d10e5a`), strided Triton QK-norm (`72dedd23c`), fused MC2, fused o_proj+AR, EE1006 KV fix, MTP-under-ACL-graph fix |
| Base image | `quay.io/ascend/vllm-ascend:v0.30.0-a5-openeuler` (only a base — engine code is overridden, see step 2) |
| Checkpoints | serve: `/mnt/sfs_turbo/models/IQuest-Q1-W8A8C8-mxfp8` (`--quantization ascend`); MTP draft: `/mnt/sfs_turbo/models/IQuest-Q1/mtp` (bf16 tree) |
| Hardware | 2 nodes × 8 Ascend 950DT (TP8 per engine) |
| Deployment scripts | SFS workspace `deploy/iquest-1p1d-2m-v0.30.0-mooncake-prof-n67/` (**not in git** — the commands in this page are the ground truth) |

Validated performance (closed-loop, GSM8K 90% prefix hit, 1k out): SLA point at
concurrency **14** for 64k input and **9** for 100k input, TPOT 10.4–10.7 ms,
100% success. See the benchmark page for details.

## 1. Topology

| Role | Host | Ports |
|---|---|---|
| Mooncake master | P0 (prefill node) | 50088 |
| Prefill P0 | node A, e.g. 10.222.39.253 | API 7100, KV 28010 |
| Decode D0 | node B, e.g. 10.222.44.20 | API 7100, KV 29010 |
| Proxy (entry) | P0 container (or a dedicated front node) | 1999 |

Below, `nodeA` = prefill host, `nodeB` = decode host. Bring-up order:
**master → decode → prefill → proxy**.

## 2. Get the code (on SFS, visible to both nodes)

```bash
cd /mnt/sfs_turbo/work/chensq/infer        # any SFS dir mounted on both nodes
git clone git@github.com:liuhy1213-cell/vllm-ascend.git vllm-ascend-prof
cd vllm-ascend-prof
git checkout iquest-q1-pd-quant-prof
git reset --hard 72dedd23c                 # pin the validated version
```

Containers mount this tree at `/workspace` with `PYTHONPATH=/workspace`, which
overrides the vllm-ascend bundled in the image.

## 3. Deployment directory

One directory (SFS), mounted into containers as `/pd`:

```
deploy/iquest-1p1d-2m-v0.30.0-mooncake-prof-n67/
├── env.sh                  # all tunables (topology, ports, scheduling)
├── env.override.sh         # graph/MTP/optimization stack (sourced last, wins)
├── env.pool.override.sh    # ENABLE_KV_POOL=1
├── container.sh            # create the idle container for this host's role
├── start.sh                # start/stop master|decode|prefill|proxy
├── mooncake/               # run_master.sh + rendered mooncake.json
├── prefill/decode/         # launch_engine.sh per role
└── logs/                   # engine + mooncake + proxy logs (survive restarts)
```

Key `env.sh` values for the node7/node6 deployment (fill in your own IPs for a
new deployment):

```bash
MODEL_PATH="/models/IQuest-Q1-W8A8C8-mxfp8"
QUANT_ARGS="--quantization ascend"
SERVED_MODEL_NAME="IQuest-Q1"
NIC_NAME="enp39s0f3"
P0_IP="10.222.39.253"            # prefill node
D0_IP="10.222.44.20"             # decode node
P0_CONTAINER="iquest-pd-p-n67"
D0_CONTAINER="iquest-pd-d-n67"
SFS_ROOT="/mnt/sfs_turbo/work/chensq/infer/iq-vllm-bf16"
SFS_REPO="${SFS_ROOT}/vllm-ascend-prof"          # step 2 checkout -> /workspace
SFS_DEPLOY="${SFS_ROOT}/deploy/iquest-1p1d-2m-v0.30.0-mooncake-prof-n67"
PREFILL_API_PORT=7100;  DECODE_API_PORT=7100
PREFILL_KV_PORT=28010;  DECODE_KV_PORT=29010     # >=28000: avoids AscendDirectTransport range [20000,28000)
PROXY_PORT=1999
MAX_MODEL_LEN=131072;   BLOCK_SIZE=128
ENABLE_KV_POOL=1                                 # via env.pool.override.sh
MOONCAKE_MASTER_PORT=50088
MOONCAKE_GLOBAL_SEGMENT_SIZE="24GB"              # per rank; 16 ranks = 384 GB pool
```

`env.override.sh` carries the validated optimization stack (do not drop these
when re-deploying):

```bash
ENABLE_GRAPH=1; PREFILL_ENABLE_GRAPH=0; DECODE_ENABLE_GRAPH=1     # P eager, D ACL graph
GRAPH_CUDAGRAPH_MODE="FULL_DECODE_ONLY"
GRAPH_CAPTURE_SIZES_JSON='[1,2,4,8,16,24,32,48,64,80,96,112,128,160,192,224,256,320,384,448,512,640,768,896,1024]'
DECODE_SPEC_CONFIG='{"method":"eagle","model":"/models/IQuest-Q1/mtp","num_speculative_tokens":3}'   # depth 3
DECODE_EXTRA_ARGS="--kv-cache-memory 34359738368 --enable-expert-parallel"   # pin 32 GiB + EP8
PREFILL_EXTRA_ARGS="--enable-expert-parallel"
PREFILL_ADDITIONAL_CONFIG='{"enable_fused_mc2":1,"enable_iquest_triton_qk_norm":1,"enable_fused_o_proj_ar":1}'
DECODE_ADDITIONAL_CONFIG='{"ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false},"enable_cpu_binding":true,"multistream_overlap_shared_expert":true,"recompute_scheduler_enable":true,"enable_fused_mc2":1,"enable_iquest_triton_qk_norm":1,"enable_fused_o_proj_ar":1}'
```

## 4. Create containers (once per host)

```bash
ssh nodeA "cd <deploy-dir> && bash container.sh p"    # -> iquest-pd-p-n67
ssh nodeB "cd <deploy-dir> && bash container.sh d"    # -> iquest-pd-d-n67
```

Privileged, host network/IPCs, 8 davinci devices + Ascend aux devices, driver
bind-mounts, checkpoints read-only at `/models/...`, worktree at `/workspace`
(`PYTHONPATH=/workspace`), deploy dir at `/pd`, ATB_* runtime env set. If a
container already exists the script skips creation; rebuild = `docker rm -f` first.

## 5. Bring-up

```bash
# 1) master on the prefill node
ssh nodeA "cd <deploy-dir> && bash start.sh start master"
# 2) decode first (consumer starts before producer)
ssh nodeB "cd <deploy-dir> && bash start.sh start decode"    # ready in ~300 s
# 3) prefill
ssh nodeA "cd <deploy-dir> && bash start.sh start prefill"   # ready in ~170 s
# 4) proxy (see §6)
```

Each `start` subcommand blocks until its `/health` returns 200 (cold start from
SFS can take 10+ min — 606 G of weights). Logs: `<deploy-dir>/logs/{prefill,
decode,mooncake}/`.

### Reference: what start.sh actually launches

<details><summary><code>mooncake_master</code> (P0 container) + <code>mooncake.json</code></summary>

```bash
mooncake_master --port 50088 \
  --eviction_high_watermark_ratio 0.9 \
  --eviction_ratio 0.1 \
  --default_kv_lease_ttl 11000 \
  > /pd/logs/mooncake/master.log 2>&1
```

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

TTL 11000 ms must exceed ASCEND_TRANSFER_TIMEOUT (~33 s nominal).
</details>

<details><summary><code>vllm serve</code> decode (nodeB, kv_consumer)</summary>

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
      "enable_fused_mc2":1,"enable_iquest_triton_qk_norm":1,"enable_fused_o_proj_ar":1}'
```
</details>

<details><summary><code>vllm serve</code> prefill (nodeA, kv_producer)</summary>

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
  --additional-config '{"enable_fused_mc2":1,"enable_iquest_triton_qk_norm":1,"enable_fused_o_proj_ar":1}'
```
</details>

## 6. Proxy (the only client-facing entry)

Standard: run inside the P0 container on port 1999.

```bash
ssh nodeA "cd <deploy-dir> && bash start.sh start proxy"
# readiness probe is /healthcheck on the example proxy (not /health)
curl -s -o /dev/null -w '%{http_code}\n' http://<P0_IP>:1999/healthcheck
```

n67 variant: to keep a historical entry URL, the proxy was instead started on a
front node (new5) pointing at the current P/D backends:

```bash
exec /usr/local/python3.12.16/bin/python3 \
  /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
  --host 0.0.0.0 --port 1999 \
  --prefiller-hosts 10.222.39.253 --prefiller-ports 7100 \
  --decoder-hosts  10.222.44.20  --decoder-ports 7100 \
  >> /pd/logs/proxy/proxy-repoint-n67.log 2>&1
```

`start.sh stop prefill|decode` does **not** stop the proxy — it keeps forwarding
to dead backends. Handle the proxy before taking engines down.

## 7. Verification checklist

```bash
# 1. engine health
curl -s -o /dev/null -w '%{http_code}\n' http://10.222.39.253:7100/health   # P -> 200
curl -s -o /dev/null -w '%{http_code}\n' http://10.222.44.20:7100/health   # D -> 200

# 2. pool proof: 16 ranks x 24 GB = 384 GB, 16 clients
grep -a 'Master Admin Metrics' <deploy-dir>/logs/mooncake/master.log | tail -1 \
  | grep -oE 'Mem Storage: [^|]*|Clients: [0-9]+'

# 3. connector proof (run tr on the HOST side, not inside the container)
ssh nodeA 'docker exec iquest-pd-p-n67 cat /proc/<pid>/cmdline' | tr '\0' '\n' | grep -E 'MultiConnector|kv_port'

# 4. end to end (expect HTTP 200; first cold request ~12 s)
curl -s -m 120 http://<entry>:1999/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"IQuest-Q1","messages":[{"role":"user","content":"1+1=? answer with a number only"}],"max_tokens":16}'
```

Runtime proofs in logs: P shows `Delaying free of N blocks`, D shows
`KV cache transfer for request`, master `Mem Storage` grows as keys land.

## 8. Stop / restart

```bash
ssh nodeB "cd <deploy-dir> && bash start.sh stop decode"
ssh nodeA "cd <deploy-dir> && bash start.sh stop prefill"    # TERM -> 30 s -> KILL orphans
ssh nodeA "cd <deploy-dir> && bash start.sh stop master"
ssh nodeA "cd <deploy-dir> && bash start.sh stop proxy"
# single-side restart = stop + start of that role
```

Never `docker restart` to kill an engine: container PID 1 is `sleep infinity`
and the SIGKILL path can leak driver memory (a wedge-locked NPU needs an OS
reboot to clear).

## 9. Pitfalls

1. **Container pid ≠ host pid** — kill host-side processes via host
   `pgrep -f "python3.*<pattern>"`; container-namespace pids are useless outside.
2. **`pgrep -f` self-matches** — the returned "pid + full cmdline" breaks `kill`
   loops; bracket the pattern (`[v]llm`) or probe TCP ports instead.
3. **`-m vllm.entrypoints.cli.main serve`-style engines don't match pgrep
   "vllm serve"** — use `bin/vllm serve` / `python3.*vllm` / `VLLM::` patterns.
4. **KV port base ≥ 28000** — AscendDirectTransport uses [20000, 28000).
5. **Engine code is read at process start** — the bind-mounted worktree is not
   hot-reloaded; restart engines after changing it.
6. **Host aliases don't resolve between nodes** — orchestrate via SSH from one
   workstation.
