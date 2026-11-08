# KV-C8 Block-Outer Overlay on Ascend (IQuest-Q1, single node)

The follow-up to [PD-Disaggregated Hybrid KV Cache](PD-Hybrid-KV-Optimization),
which ended on a teaser: *"A 24% KV-C8 gain exists but needs a different
allocator geometry."* This page is that geometry — block-outer per-group pages
plus exact-value KV grouping — what it took to bring it up, the four mechanisms
that killed every earlier attempt, and why the measured capacity gain is
×1.18 and not the paper ×1.24.

- **Date**: 2026-11-08
- **Hardware**: 1 node × 8 Ascend 950DT (cross-checked on a 2-node 1P1D deployment)
- **Serving**: vLLM-Ascend colocated, V2 model runner, MTP eagle, TP8 + expert
  parallel, `--block-size 512 --kv-cache-dtype mxfp8
  --kv-cache-dtype-skip-layers sliding_window`, plus a
  `VLLM_ASCEND_ENABLE_C8_MIXED_OVERLAY` gate for the new allocator path
- **Model**: IQuest-Q1 (W8A8C8 mxfp8 checkpoint, whose recipe carries the
  MXFP8 KV scales). 25 full-attention layers, 63 sliding-window layers (all
  window 4096), 1 MTP draft layer.
- **Load**: 64k input (90% shared prefix) / 1k output, `ignore_eos`, closed
  loop at concurrency 28

## Result

| Gate | Result |
|---|---|
| Bring-up | 5 groups with page sizes `[135168, 262144, 262144, 262144, 262144]`; `bytes_per_block` = 5,505,024 (exact design match); 8,495 blocks; draft-layer capture clean, zero dtype-mismatch crash signatures |
| Capacity | 2,696,020 KV tokens, "Maximum concurrency @131k" = 20.57×; A/B vs bf16 KV **×1.1815** (2-node PD deployment cross-check: ×1.1786, Δ0.25%) |
| Accuracy | GSM8K-100 96 (bf16 leg 97, gate ≥96); needle-in-haystack 128k 6/6 on two seeds; sink-attention retest pass |
| Perf gate (c28 × 2) | median 1,036.8 vs the bf16-KV anchor 1,036.9 output tok/s (**−0.01%**); TPOT p50 23.6 / 22.5 ms (SLA ≤ 25); 112/112 completed × 2, zero failures |
| 2 h soak | c28, 7,200 requests back-to-back, **111.0 min under load** — the first full-length run of this gate (previous best 57 min): **7,200/7,200 completed, zero failed**; 0 preemptions / 0 OOM / 0 error lines in the engine log; output **1,081 tok/s per instance (+4.3% vs the short-run gate median — no long-run decay)**; TPOT p50/p99 25.0/35.1 ms (p50 rides the 25 ms SLA line, +1.5–2.5 ms over the short gate runs, flat with no divergence); TTFT p99 1.65 s — better than the gate runs because the prefix cache stays fully warm for hours |

MTP quality at the anchor workload: acceptance 32.3%, accepted length 2.62 at
64k context (3.89 on the production chat workload — same split as before).

## Why ×1.18 and not the promised ×1.24

The ×1.238 figure from the PD page was computed for the four-group form where
the MTP draft layer rides inside the full-attention group at zero marginal
`bytes_per_block` cost. That absorption has to be undone, because the draft
layer is **not in the C8 recipe** — the KV v-scale dict only has the 25
full-attention layers — so a draft inside a C8 group is either quantized
without scales or forced through a C8 kernel with no recipe.

With the draft promoted to a real fifth group (bf16, keeping its trained
512-token `SlidingWindowSpec`), both legs pay the draft's page cost, and the
per-token accounting closes exactly:

| Leg | bytes/token | bpb | pinned by |
|---|---:|---:|---|
| OFF (all bf16), pre-D3 | 13,312 | 6,815,744 = 26 × 262,144 | full group incl. draft |
| OFF (all bf16), with draft split out | 12,800 | 6,553,600 = 25 × 262,144 | full group |
| ON (full group C8) | 10,752 | 5,505,024 = 21 × 262,144 | **sliding groups** |

Paper ratio: 12,800 / 10,752 = **1.1905**; measured 1.1786–1.1815 (the ~0.8%
gap is whole-block rounding and per-leg reserved pools). Note the ON leg is
pinned by the *sliding* groups, not by C8: the quantized full group
(25 × 135,168 = 3,379,200 B) sits below the bf16 sliding floor. The C8 win is
exactly "drop the full group below the sliding floor and stop wasting 39% of
its slots", nothing more — the hard ceiling with sliding groups left in bf16
is ~1.7×.

**Judge capacity by the block-count ratio, never by back-computing
concurrency from the startup log.** The "Maximum concurrency" line is
bookkeeping with unmodeled terms (ours was off by Σ≈413 requests' worth); it
is fine as a sanity anchor and wrong as an estimator.

## The four mechanisms that killed every earlier bring-up

### 1. `SlidingWindowSpec.merge()` groups by page geometry, not window

vLLM's group builder merges KV-cache specs that are `==`-mergeable, and for
sliding specs that check covers page geometry only. Our 63 sliding layers all
have the same geometry (window 4096 comes from one global config value), so
they collapse into a single 63-layer group, `bytes_per_block` is pinned at
63 × page, and ~80% of full-group slots are wasted — the overlay "worked" but
delivered almost nothing.

The 3×21 split we wanted is not present in any spec: it comes from the
*within-run position* in the layer schedule (`[full, sliding, sliding,
sliding] × 21`). The fix buckets layers by exact spec value, then splits a
sliding bucket by position `k % per_run` into `per_run` groups. Lesson: the
grouping you want may live in the block schedule, not in the spec — and
`merge()`-replay will silently erase it.

(Spec dataclasses hash by value, so the block-size lift's `dataclasses.
replace()` clones still bucket together with the originals — equality-based
grouping survives the lift.)

### 2. The min()-shrink + handshake re-init death spiral

After KV init, the engine core sets `cache_config.block_size = min(group
block sizes)`. Sliding-window specs can fall back to 128-token blocks from an
ambient-context branch in `get_supported_kernel_block_sizes`, so min() = 128.
The startup handshake then re-runs `vllm_config.__post_init__()` on exit,
which validates block size against the C8 kernel requirement (multiple of
512) — and raises `C8_MXFP requires --block-size to be a multiple of 512`
even though you *passed* 512 on the CLI. Every pre-fix bring-up died here.

The log order is genuinely misleading: worker startup and KV-init messages
appear *before* the crash, because they run inside the handshake's `with`
block. If your traceback looks like it happens "after" the workers are up,
check whether you are inside a handshake re-init before debugging the wrong
layer.

Fix: lift the overlay's kernel block sizes to their LCM so every group's
spec carries the 512-token geometry explicitly (and the min() can no longer
shrink).

### 3. The draft is not in the C8 recipe — and its escape hatch breaks upstream grouping

Giving the draft a real bf16 group (above) keeps it out of the C8 path, and
accuracy is unchanged because kernels capture their window at
implementation-init. But a *singleton* group poisons upstream's n:1 grouping
heuristic (`group_size = min(bucket)` collapses every larger bucket to
singletons): 89 single-layer groups, and in a P→D deployment the patch-7
reconciliation then fails on every transfer — the OFF leg loses all KV
transport, the decode side re-prefills per request, throughput collapses 14×.

Fix: when a speculative draft produces a singleton bucket alongside larger
buckets, route the whole grouping through the exact-value bucketing path
instead of the n:1 heuristic. Symptom to remember: capacity and group counts
look plausible, but PD transfers fail wholesale and the decode engine's
prefix cache hit rate goes to zero.

### 4. Connector geometry for mixed page sizes

With groups aliasing one backing at different page sizes, the connector must
separate `block_len` (the group's own page bytes) from `block_stride` (the
pool's `bytes_per_block`), size peer KV buffers by the **peer's** stride, and
gate eligibility on the block-outer layout with an explicit reshape-extent
guard. Follow-up (in validation): packing same-spec group layers into one
transfer per block-run — without it, a P→D overlay pull walks the whole group
run per layer, ~61 GB per 64k request vs ~0.73 GB precise (an 84× transfer
inflation that costs 7.6% end-to-end on the PD form; single-node has no
transfer, which is why its overlay number is clean).

## The verification protocol (five gates)

Short runs prove "fast and accurate"; nothing proves "stable" except hours.
The protocol, in order:

1. **Bring-up signals** — group shape, `bytes_per_block` exact design value,
   block count, draft capture, and a watch for dtype-mismatch crash
   signatures (`DT_BFLOAT16` / `DT_FLOAT8_E4M3FN` errors mean a layer got the
   wrong allocator).
2. **Capacity A/B** — same tree, overlay env off vs on; report the NB ratio.
3. **Accuracy trio** — GSM8K-100 (gate ≥96), needle-in-haystack at 128k on
   two seeds, and the sink-attention retest that the quantization README
   requires before enabling C8.
4. **Perf gate** — two c28 runs, median vs the bf16-KV anchor. Anchor units
   are a trap: our 1,036.9 is **per 8-card instance** output tok/s, not per
   card; a transcription error there survives for days.
5. **2 h soak** — closed loop at c28 with `num_prompts` sized so the run
   cannot finish early (7,200 here ≈ 116 min), watching preemptions, OOM,
   TPOT drift, and error-line counts. First full-length completion of this
   gate on any of our deployments.

## Ops lessons (each of these cost us a restart)

- **Never relaunch an engine within ~90 s of killing the previous one.**
  TERM → poll exit → KILL → then wait until `npu-smi info` shows "No running
  processes" on all 8 cards. Skipping the wait crashes the next engine at
  `torch.manual_seed` with `halSqCqAllocate failed` (error 507899,
  `rtStreamCreateWithFlags` internal error) — a driver SQCQ leak, not a code
  bug.
- **Launcher scripts that derive their deploy dir from `BASH_SOURCE` put
  logs wherever the script lives.** A shadow copy on container-ephemeral
  storage silently loses your engine log on rebuild. Pin `LOG_ROOT` to
  mounted storage, and give **each engine its own log root** — two engines
  sharing one file truncate each other into invisible inodes.
- **On a box shared by several automation sessions:** agree role-named
  subdirectories up front, `rm` only your own, and kill engines with
  `pkill -f '[v]llm serve'` — a worker process title with a capital `VLLM::`
  escapes a lowercase pattern, and a bare `pkill vllm` takes out the
  benchmark proxy with it.
- **Stale bytecode in long-lived containers:** `inspect` reads the new
  source while `import` still uses the old `.pyc`, so the debugger shows your
  patch while the engine runs without it. `rm -rf __pycache__` before
  concluding a patch is inert.
- **`vllm bench serve` textifies the whole random dataset before the first
  request.** 7,200 prompts × 64.6k tokens = ~67 min of single-core CPU,
  invisible if you detach the client. It is outside the measured window but
  dominates soak wall-clock; pre-generate the dataset or lower
  `--num-prompts` when iterating.

## What is still open

- **Transfer merge for the PD form**: validated on the real P→D path — merged
  views fire, per-request transfer drops to ~571 MB (below the bf16 leg's
  731 MB) — and with it the −7.6% PD-side gap **did not** move, falsifying the
  transfer-inflation attribution. The real finding is a load-dependent C8
  step-time degradation specific to the PD decode side; full story and evidence
  in [KV-C8 Overlay on the PD form](KV-C8-Overlay-PD-Form-AB).
- **Mainline reflow** of the S2 series (grouping, block lift, draft handling,
  connector geometry) after the PD-form findings settle.

See also: [PD-Disaggregated Hybrid KV Cache](PD-Hybrid-KV-Optimization) for
the S1 stage and the three connector/allocator gaps it fixed.
