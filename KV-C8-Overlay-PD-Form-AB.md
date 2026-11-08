# KV-C8 Overlay on the PD form (IQuest-Q1, 2-node 1P1D A/B)

The disaggregated companion to
[KV-C8 Block-Outer Overlay (single node)](KV-C8-Block-Outer-Overlay): the same
block-outer mixed-page allocator validated end-to-end through a 1P1D PD stack
(Mooncake realtime KV transfer + MTP), where the prefill side produces C8 KV,
the connector ships it, and the decode side runs on it. Single-node numbers
prove the allocator; this page is where the connector, the draft group, and
the transfer path all meet — and where one of the single-node page's open
items got resolved and one of its attributions got falsified.

- **Date**: 2026-11-08 (evening session)
- **Hardware**: new78 — new7 (10.222.36.53) = prefill, new8 (10.222.41.88) =
  decode, 8× Ascend 950DT each, TP8 + EP8 per engine, Mooncake proxy entry
  `new7:1999`
- **Engine**: V2 runner, MTP eagle depth 5, D-side FULL_DECODE_ONLY ACL graph,
  hybrid KV cache manager, W4A4C8-mxfp4 checkpoint (KV C8 recipe in the tree);
  ON leg adds `VLLM_ASCEND_ENABLE_C8_MIXED_OVERLAY=1` +
  `--kv-cache-dtype mxfp8 --kv-cache-dtype-skip-layers sliding_window`
- **Tree**: `vllm-ascend-s2a` worktree (detached pins, no in-flight drift):
  `79fe1b146` (S2 Patches 1–7 + D3 + docs) → `9d6b572e9` (singleton-grouping
  fix) → `c619b1c36`+`d5b288c97` (transfer-merge harness + patch). Mirrored on
  the `temp/s2-patch5-block-lift` line as `0e03e87a7`/`e4b42310b`.
- **Load**: 64k input (90% shared prefix, `repeatRate0.9`) / 1k output,
  open-loop rate 1.8, 400 prompts per leg; accuracy trio runs through the
  proxy so every request crosses the real P→D transfer path.

## The PD-only bug: a singleton draft bucket shatters decode-side grouping

Single-node, the draft's bf16 `SlidingWindowSpec(512)` fifth group costs
nothing but pool accounting. Under PD it detonates: the upstream n:1 grouping
heuristic takes `group_size = min(bucket layer counts)`, the draft singleton
drives that to 1, and the decode engine builds **89 single-layer groups**
(prefill keeps the proper `[25, 21, 21, 21]`):

```
decode: kv cache group sizes [128 × 89]        ← shattered
prefill: kv cache group sizes [128, 128, 128, 128]
connector: Hybrid KV layout per-group=[1 × 89] vs [25, 21, 21, 21]
RuntimeError: group 0 has 1 transfer addresses locally but 25 on the peer
```

The Patch-7 per-group reconciliation did exactly what it was designed to do —
fail loudly instead of silently cross-wiring groups. 2,768 raised transfers in
the first OFF-leg bring-up; every request fell back to a full decode-side
re-prefill and throughput collapsed. Capacity and group counts look plausible
in the startup log — the only visible symptom is the misalignment traceback.

Fix (`9d6b572e9` / `0e03e87a7`): when speculative decode is on and a singleton
spec bucket exists, route grouping through the exact-value bucketing path (the
same `_get_c8_mixed_overlay_groups` the overlay uses — pure value bucketing +
within-run split, no C8 geometry) and annotate the draft group. Decode lands
on `[25, 21, 21, 21, 1]` with the draft bucket last, prefill keeps the
upstream `[25, 21, 21, 21]`, and the Patch-7 shared-prefix walk skips the
extra draft group as designed.

## Capacity A/B (same tree, block 512, overlay env off vs on)

| Metric | OFF (5-group bf16) | ON (C8 overlay) | ratio |
|---|---:|---:|---:|
| Decode-side "Maximum concurrency @131k" | 35.17× | **41.45×** | **×1.1786** |
| Decode-side KV tokens | 4,610,171 | 5,433,173 | ×1.1785 |
| `bytes_per_block` | — | **5,505,024** (exact design anchor) | — |
| num_blocks (decode, 65,504 MiB pool) | — | 12,477 | — |
| Group geometry | D `[25,21,21,21,1]` / P `[25,21,21,21]` | pages `[[135168],[262144]×4]` D / `×3` P | — |

Cross-checks: single-node ×1.1815 (Δ 0.25%); the accounting closes at the
per-token level exactly as the single-node page derives (paper 1.1905,
whole-block rounding explains the rest). Judge by block-count/KV-token ratios.

## Accuracy trio through the real transfer path (two rounds, both green)

Every accuracy request went through the proxy → prefill → Mooncake transfer →
decode chain, so the C8 bytes were produced, shipped, and consumed in
production topology:

| Gate | Round 1 (pre-merge) | Round 2 (post transfer-merge) |
|---|---|---|
| GSM8K-100 | 98, 97 (errors=0) | 97 (errors=0) |
| Needle 128k, two seeds | 6/6 | 3/3 (seed 20261108) |
| QFA probe | k=mult/v=mult wins (out_err 0.042, lse 0.0017) | same |

## Transfer merge: validated, and the reason the −7.6% attribution died

Without packing, an overlay P→D pull walks the whole group run per layer —
~61 GB per 64k request vs ~0.73 GB precise (84×). The merge patch packs
same-spec group layers into one transfer per block-run (`e4b42310b` /
`d5b288c97`), gated on runtime-verified packed bases + symmetric pitch, with
a byte-identical per-layer fallback. On the real PD path the DEBUG line shows
the merged views actually fire:

```
HYBRID-XFER groups=5 addrs=89 per_group_views=[1, 1, 1, 1, 0]
  (4 merged group views + the per-layer draft; ~571 MB per 64k request)
```

571 MB is *less* than the OFF leg's 731 MB — the C8 overlay now transfers
fewer bytes than bf16. And that is exactly why the transfer-inflation story
dies: with the merge active and transfer volume below the bf16 leg, the PD
A/B throughput did not move (99,183 vs 99,134 tok/s at rate 1.8; the un-merged
leg was 99,134 too). **The −7.6% (99.2k vs OFF 107.3k) was never the
connector's volume.** The patch stays — it is correct, cheaper than bf16, and
removes an 84× footgun — but it was not the bottleneck.

## The actual PD finding: load-dependent C8 step-time degradation

Same tree, same 30-prompt open-loop probe, only the overlay env differs:

| Regime | OFF TPOT | ON TPOT | step time (TPOT × ~2.5 accept) |
|---|---:|---:|---|
| Low load (~15 in flight) | 16.9 ms | **14.7 ms** | OFF 44 ms / ON ~38 ms — **C8 wins** |
| High load (~40–56 in flight, 400-prompt legs) | 22.1 ms | 33.3 ms | OFF ~57 ms / ON ~73 ms |

The step-time slope under load is ~3× steeper with the overlay ON (+35 ms vs
+13 ms from low to high load). Acceptance length is the same band on both
legs (~2.2–2.6), so this is per-step cost, not draft collapse; prefill is not
the constraint (prefix-hit semantics checked: the P engine's ~11.5k tok/s
"prompt throughput" is the non-cached 10% at 1.8 req/s, with 89.4% hit rate).

**The decode kernel is exonerated**: a single-node c32/c64 A/B on the same
tree without PD shows ON ≥ OFF everywhere (c32 +3.2% throughput / TPOT parity;
c64 **+19.2%** throughput with *lower* TPOT — the ×1.18 capacity win landing
cleanly at saturation). The degradation therefore lives in a **PD decode-side
path × C8** interaction. Candidates, in no particular order: FIA v2 reading
cross-machine-transferred block tables; the MTP draft + C8 page geometry
combination at high decode batch on D; PD block-table composition differences
vs a locally-prefilled cache. Next step: profile the decode section on the PD
form (the single-node form cannot reproduce it, so profiling there would chase
nothing).

## How to read the two pages together

| Question | Single node | This page |
|---|---|---|
| Does the allocator deliver capacity? | ×1.1815 | ×1.1786 (connector + draft in the loop) |
| Is C8 KV accurate end to end? | local only | **through real P→D transfer** |
| Is the connector geometry right? | n/a | merged views on, 571 MB < bf16's 731 MB |
| Is C8 free at runtime? | yes (c28 anchor −0.01%, 2 h soak clean) | **at low load yes; at high load a 3× step-time slope appears — open** |

## Artifacts

All under `/mnt/sfs_turbo/work/chensq/infer/iq-vllm-bf16/deploy/iquest-1p1d-2m-mooncake-new78/`:
engine log snapshots `logs/s2ab/{off,on}/`, bench JSONs
`logs/bench/pd_{off,on}-rate1.8.json`, accuracy runs in
`deploy/iquest-sla-throughput/logs/sink_retest_1108_{2107,2205}/`; single-node
cross-check benches in `evalscope-sla-kit`-adjacent `logs/bench/` on 43.87 and
46.181 (`b_smoke_xl_*`).

## Status

- **Merged into the S2 line**: singleton-grouping fix (`9d6b572e9`), transfer
  merge (`e4b42310b`), the 21-case connector alignment harness (`054a9f903`).
- **Open**: the PD high-load C8 step-time slope — needs profiler evidence on
  the PD form before the overlay becomes the production PD default. Capacity
  (×1.18) and accuracy gates are done and reproducible.
- **Ops note**: re-creating the ON configuration on new78 is the three-line
  `env.override.sh` block + `BLOCK_SIZE=512` + `SFS_REPO` repoint documented
  in the deploy-dir backups (`*.bak-s2ab`).

See also: [KV-C8 Block-Outer Overlay (single node)](KV-C8-Block-Outer-Overlay)
for the allocator design, the four bring-up killers, and the five-gate
protocol; [PD-Disaggregated Hybrid KV Cache](PD-Hybrid-KV-Optimization) for the
S1 stage.
