# PD-Disaggregated Hybrid KV Cache on Ascend (IQuest-Q1, 1P1D)

Notes from taking an IQuest-Q1 prefill/decode-disaggregated deployment from
2.2k to 7.1k total tokens/s per NPU inside its latency SLA, and the three
vllm-ascend gaps that only surface once the hybrid KV cache manager is on.

- **Date**: 2026-11-08
- **Hardware**: 2 nodes × 8 Ascend 950DT (1 prefill node + 1 decode node, TP8 each)
- **Serving**: vLLM-Ascend `v0.30.0-a5-openeuler`, Mooncake P→D KV transfer,
  MTP eagle ×5, `FULL_DECODE_ONLY` ACL graph on the decode side
- **Model**: IQuest-Q1; final run uses the W4A4C8 mxfp4 checkpoint (164 GB),
  attention W8A8 + experts W4A4, KV cache kept in bf16
- **Load**: 64k input / 1k output, 90% shared prefix, `ignore_eos`
- **SLA**: mean TPOT ≤ 25 ms **and** p99 TTFT ≤ 4 s

## Result

| Metric | Baseline | After |
|---|---:|---:|
| Decode-side KV pool | 1,074,944 tokens | **4,512,525 tokens** |
| Decode `Maximum concurrency @131k` | 8.20× | **34.43×** |
| SLA-compliant throughput (total tok/s per NPU) | ~2,250 | **~7,105 (3.15×)** |
| mean TPOT at that point | 16.3 ms | 21.5 ms |
| p99 TTFT at that point | 2.4 s | 2.3–2.6 s |
| GSM8K-100 through the PD path | 94–95 | **96**, 0 errors |

Steady state was measured with five consecutive runs of 1,200 requests at
1.75 req/s (57 minutes under load): 7,101 / 7,107 / 7,091 / 7,116 / 7,105
tok/s per NPU, drift < 0.4%, zero failed requests, zero preemptions.

## What actually moved the needle

1. **Re-enable the hybrid KV cache manager** (drop
   `--disable-hybrid-kv-cache-manager`). The model has 25 full-attention and
   63 sliding-window layers; with the flag on, all 88 layers are promoted to
   full attention and every sliding layer stores its KV at full length. This
   alone took the decode pool from 1.07M to 3.22M tokens.
2. **W4A4C8 weights** (164 GB vs 309 GB): weights drop from 39.7 to 21.35 GiB
   per card, which the planner hands back as KV — 3.22M → 4.51M tokens.
3. **Two configuration details** that matter as much as the code:
   - turn the external KV *pool* off (it contributed 1.7% prefix hits while
     its block-hash keys conflict with sliding-window block reuse), but keep
     the **HBM prefix cache** on the prefill side — that is where the 94% hit
     rate comes from;
   - raise `max-num-batched-tokens` above the request length (4,096 could not
     hold one 6,400-token request).

## Three gaps in vllm-ascend that only appear with hybrid on

### 1. The Mooncake connector had no generic hybrid registration branch

`register_kv_caches` handled the uniform layout, Mamba models and the
DeepSeek-V4 shared-page layout; a GQA full + sliding-window model fell through
to `TypeError: Mooncake connector does not support this type kv_cache now`.

The fix registers one transfer address and block length per layer (reusing the
interleaved `[K_b | V_b]` span detection) and fills `addr_group_idx`, which the
hybrid transfer loop uses to pick the right per-group block ids. **The order
matters**: emit addresses in *model layer order*, not dictionary order. The
runner hands `kv_caches` over group-major, and a speculative-decoding draft
layer inside the first group shifts every later index by one — the pool sizes
still look right, but the decode side silently reads another layer's KV. The
symptom was a first-token logprob that differed from the prefill engine by
2–3 nats, non-deterministically.

### 2. Attention-only hybrid duplicated the whole pool

`_allocate_kv_cache` only enabled the single shared `hybrid_backing` when the
model **also** had Mamba layers. A full + sliding-window model therefore
materialised one private buffer per layer (`num_blocks × page_size` each),
3.4× the memory vLLM budgets, and the planner compensated by scaling the
budget down by `largest_group / sum_of_all_layers` (0.29 here). The net effect:
enabling hybrid made the pool **smaller** than the uniform layout it replaced
(940k vs 1.07M tokens).

The groups alias one backing from byte 0 and a block id belongs to one group
at a time, so one allocation serves all of them; the allocator just has to
expose each layer as a contiguous `num_blocks × page` run. The same predicate
then has to make the worker skip the per-layer budget scale.

### 3. `envs` in that module is `vllm.envs`

Importing `vllm_ascend.envs` as `envs` silently shadows it; the failure shows
up much later as
`AttributeError: module 'vllm_ascend.envs' has no attribute 'VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT'`
followed by `malloc(): unsorted double linked list corrupted`. Use an alias.

## Sizing math worth knowing before you try hybrid

vLLM splits layers into equal-size groups: 26 full + 63 sliding becomes four
groups of 26 / 21 / 21 / 21 layers, and `bytes_per_block` is the *largest*
group's pages (26 × 65,536 B here), not the sum. A 64k request costs
500 blocks in the full group plus ~32 in each sliding group — 596 blocks. The
sliding groups therefore waste most of each block (their pages are only live
inside the window), which is why splitting into more, smaller groups is what
makes hybrid pay off.

## Measurement lessons

**Short runs overstate the operating point.** Throughput equals
`achieved req/s × tokens per request`, and a one-minute burst never reaches the
offered rate. A 120-prompt run offered at 2.2 req/s completed 1.57 req/s; the
same shape at 1.8 req/s over 1,200 prompts held 1.75 req/s for 11 minutes. A
1,200-prompt run at rate 2.0 sustained 1.93 req/s but its p99 TTFT reached
23 s — the decode side sat pinned at `max-num-seqs` with a waiting queue that
never drained. Sustained capacity was ~1.9 req/s, so the operating point is
1.8, and only a long run shows it.

**Do not gate correctness on generated text.** Two engines with different
batching flip greedy choices on near-ties (a 0.02–0.03 logprob gap is enough).
Compare the **first-token logprob** instead: the prefill engine's top-1 token
must land in the decode engine's top-5 with |Δlogprob| ≤ 0.1 nat. Misaligned
KV shows up as 2–3 nats.

**Kill benchmark clients inside the container.** Killing the host-side wrapper
leaves the container-side client running; two overlapping runs add their
arrival rates together and every latency number becomes fiction.

## What did not help (measured, negative results)

- `enable_fused_o_proj_ar` + `enable_iquest_triton_qk_norm` together:
  within the ±5% noise band at rate 1.8 (4,845 / 5,095 vs 5,008 / 5,122).
- MTP depth 3 instead of 5: 6,448 vs 6,388 tok/s per NPU, but TPOT rose from
  20.8 to 23.1 ms — acceptance saturates in the first two or three draft
  tokens while the verify pass still streams the full weight set.

## Where the remaining headroom is

A `torch_npu` profile of the decode step at 64k context (628 steps, op time
per step 24.9 ms) splits as: MoE matmuls 29.7%, attention 25.2%, elementwise
17.4%, RMSNorm 8.2%, routing 7.6%, other matmuls 7.4%, quantization 4.5%.
Attention is the most attractive target, but KV-C8 (`--kv-cache-dtype mxfp8`)
only applies to the full-attention group: the sliding-window operator has no
exact path for masked-window attention under quantization yet, and the P→D
connector copies raw blocks, so both sides must agree on the dtype. That leaves
a ~1.24× pool increase from C8 on the full group alone, which additionally
requires switching the KV allocator to block-outer geometry so groups with
different page sizes cannot overlap.

## Verified across three deployment shapes

The same change set was checked in three configurations, and the last one is
worth knowing about if you only run colocated vLLM:

| Shape | Gate | Result |
|---|---|---|
| 1P1D, TP8 each | KV pool, first-token logprobs, throughput | 4.51M decode tokens; five-length logprob gate passes at 0.0005 nat; **7,095 tok/s per NPU** at 1.75 req/s, TPOT 21.6 ms, p99 TTFT 2.7 s, 0 failed |
| Colocated (V2 runner, bf16 KV, block 128) | KV pool, c28 closed loop, GSM8K | **KV 696,673 → 2,387,389 tokens (3.43×)**; c28 1,036.9 vs 997.5 baseline (+3.9%); GSM8K 94/95 with no new reasoning errors |
| Single node (V1 runner), smoke | health, determinism | passes; note the V1 path still logs the per-layer budget scaling, so the pool gain only appears on V2 |

The colocated row is the surprising one: the shared-pool allocation fix is not
PD-specific. Without it the planner multiplies the budget by
`largest_group / sum_of_all_layers` (0.2921 here); with it the factor
disappears, and the measured gain was 3.4268 against an expected 3.4235 — the
accounting closes to 0.1%. If you run a hybrid model on V2 without PD, check
whether you are still paying that 0.29 factor.

## A 24% KV-C8 gain exists but needs a different allocator geometry

The checkpoint can carry an MXFP8 KV recipe, and `--kv-cache-dtype mxfp8` with
`--kv-cache-dtype-skip-layers sliding_window` would quantize only the
full-attention group: `bytes_per_block` drops from 26 × 65,536 to 21 × 65,536
because the sliding group then sets the cost, i.e. a 1.24× pool.

The ratio is best reasoned about **per token**, not per block. With the C8
kernel pinned to 512-token blocks the real C8 page is 135,168 bytes (270,336 at
1,024 tokens), while a bf16 sliding layer costs 65,536 bytes per 128-token
block. Over one 512-token window: 26 bf16 layers cost 6,815,744 bytes
(13,312 B/token), whereas full-group C8 next to bf16 sliding costs
max(25 x 135,168, 21 x 262,144) = 5,505,024 bytes (10,752 B/token) - still
1.238x, with 39% slot waste in the full group and a hard ceiling near 1.7x.
Normalising the budget by token window rather than by group block size is what
keeps the accounting honest; dividing by block size is how a V2 budget ended up
over-committed by 3.4x.

It cannot be enabled on today's allocator. With the layer-outer layout, groups
alias the backing from byte 0 and each layer's page grid is its own page size,
so two *different* block ids from different groups land on overlapping bytes
(full group layer 0 block 1 covers [33,792, 67,584) while sliding layer 0
block 0 covers [0, 65,536)). Relaxing the "all groups must have the same page
size" predicate is therefore not enough - it silently corrupts KV. The fix is a
block-outer geometry (`as_strided`, `stride(0) = bytes_per_block`), a matching
change in the connector to separate `block_len` from `block_stride`, and views
that accept the strided raw tensor. Upstream says the same thing: layer-outer
is documented as supported only for uniform page sizes, and the only mixed-page
packing path is gated on `layout.is_block_outermost`.

Before touching the allocator we validated the operator on a single node, and
it came out clean: with the block-size guard bypassed, GSM8K-100 scores
{95, 97} with zero errors and the sink correction in the chain. So the C8
attention path (QFA + sink) is accurate.

The `--kv-cache-dtype-skip-layers` route itself is dead, though. That flag only
acts at module level; the platform then rewrites the block size (512 -> 1024)
and unifies every layer onto one 270,336-byte page, which forces private
per-layer allocation (the 0.2921 budget scale returns) and loses 5.3x capacity
- 448,133 tokens against 2,387,389 for the bf16 layout, because a sliding
group's 128-token block ends up paying a 270,336-byte page (2,112 B/token).

So path A is: block-outer as_strided geometry, budget semantics normalised per
token, and mixed block sizes across groups - then re-measure capacity before
anything else.

## Tuning knobs that mattered (in order)

1. hybrid KV cache manager on, external KV pool off, HBM prefix cache on;
2. W4A4C8 weights (21.35 vs 39.7 GiB per card comes back as KV);
3. prefill `max-num-batched-tokens` above one request length;
4. graph capture sizes covering the new concurrency.

Everything else we tried was inside noise or worse: fused o_proj all-reduce and
the Triton QK-norm switch together (within ±5%), a shallower MTP draft (worse
TPOT), and extra elementwise fusion (the decode step is 30% MoE matmul and 25%
attention, so single-digit wins at best).
