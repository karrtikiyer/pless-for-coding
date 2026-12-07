# CF-748 seeded controls (Qwen3-8B, DeepSeek-R1-Distill-Llama-8B) — findings, 2026-12-03

Scope: APPS CODEFORCES-interview 748-task subset, n=10 samples/task, cap 32768, thinking ON, T=1.0, seed 42, vLLM 0.32.0
venv on GPU2 (runs at repo HEAD `595109b`, runner sha256 `d8177701…`), tasks split even/odd by sorted-id position across the two
GPUs and merged into `results/_cf_interview_748_seeded/…` (the "older" unseeded files in `results/_cf_interview_748/` are never
overwritten). Eval always local: `bench.eval --dataset apps --workers 8 --skip-diversity --k 1,3,5,8,10 --t 0.1,0.3,0.5,0.7`.
Every number below was recomputed from the per-task `num_correct` / raw records on 2026-12-01..03 (pass@k from `num_correct`
with the unbiased estimator matches the stored values to 2e-16). Todo rows: A76–A81 (effk_nofloor, controls), A82 (this file's
Qwen G_k 0.05 control).

## 1. pass@k and diversity (seeded rows are the like-for-like set)

Qwen3-8B (N=748):

| config | pass@1 | pass@3 | pass@5 | pass@8 | pass@10 | cb_div (scored tasks) | cb_div (common, n=536) |
|---|---|---|---|---|---|---|---|
| seeded effk_nofloor | 63.33 | 72.86 | 75.52 | 77.50 | 78.34 | 0.4524 (557) | 0.4509 |
| seeded top-p 0.9 | 64.04 | 72.87 | 75.51 | 77.29 | 77.94 | 0.4592 (561) | 0.4566 |
| seeded G_k 0.05 | 64.26 | 73.10 | 75.59 | 77.36 | 78.07 | 0.4747 (559) | 0.4729 |
| unseeded top-p 0.9 (older) | 64.37 | 73.31 | 76.06 | 78.14 | 79.01 | 0.4656 (561) | — |
| unseeded G_k 0.05 (older) | 64.79 | 73.41 | 76.25 | 78.53 | 79.55 | 0.4679 (559) | — |

DeepSeek-R1-Distill-Llama-8B (N=748):

| config | pass@1 | pass@3 | pass@5 | pass@8 | pass@10 | cb_div (scored tasks) | cb_div (common, n=443) |
|---|---|---|---|---|---|---|---|
| seeded effk_nofloor | 48.24 | 61.68 | 65.87 | 68.93 | 70.19 | 0.4938 (482) | 0.4874 |
| seeded top-p 0.9 | 47.97 | 61.68 | 65.91 | 68.88 | 70.05 | 0.4999 (484) | 0.4916 |
| seeded G_k 0.35 | 47.58 | 60.85 | 64.86 | 67.85 | 69.12 | 0.5119 (473) | 0.5068 |
| unseeded top-p 0.9 (older) | 48.45 | 61.93 | 66.11 | 69.08 | 70.19 | 0.5061 (488) | — |
| unseeded G_k 0.35 (older) | 47.19 | 60.49 | 64.84 | 68.09 | 69.39 | 0.5149 (475) | — |

`cb_div` = unweighted mean of per-task self-CodeBLEU over tasks with ≥2 correct samples (`bench/eval/metrics.py:142-238`; 1 − mean
pairwise CodeBLEU after fence stripping + AST-fingerprint dedup). The scored-task count differs across configs because a task is
scored only if ≥2 of its 10 samples are correct (verified: scored == #tasks with num_correct ≥ 2 in all six seeded files); compare
configs on the common subset. Per-task CodeBLEU is not reproducible across Python processes (±0.016 per task max, aggregates move
~1e-4; only `self_dataflow_match` varies; cause not investigated). The unseeded rows' `cb_div` came from the older cached pipeline.

## 2. Paired contrasts, pass@1 (pp; paired task bootstrap, 5000 resamples, seed 42, percentile 95% CI; fresh generator per contrast)

| contrast | difference [CI] | tasks better/worse/equal | exact sign p | sign-flip permutation p |
|---|---|---|---|---|
| Qwen seeded G_k 0.05 − seeded top-p 0.9 | +0.23 [−0.56, +1.04] | 134 / 128 / 486 | 0.757 | 0.587 |
| Qwen seeded G_k 0.05 − seeded effk_nofloor | +0.94 [+0.11, +1.76] | 149 / 109 / 490 | 0.015 | 0.026 |
| Qwen seeded top-p 0.9 − seeded effk_nofloor | +0.71 [−0.12, +1.48] | 141 / 111 / 496 | 0.068 | 0.083 |
| Qwen seeded G_k 0.05 − old unseeded G_k 0.05 (reseed noise) | −0.52 [−1.38, +0.29] | 118 / 129 / 501 | 0.525 | 0.233 |
| Qwen seeded top-p 0.9 − old unseeded top-p 0.9 (reseed noise) | −0.33 [−1.14, +0.44] | 117 / 120 / 511 | 0.897 | 0.417 |
| DeepSeek seeded effk_nofloor − seeded top-p 0.9 | +0.27 [−0.72, +1.26] | — | — | 0.614 |
| DeepSeek seeded effk_nofloor − seeded G_k 0.35 | +0.66 [−0.35, +1.67] | — | — | 0.211 |
| DeepSeek seeded G_k 0.35 − seeded top-p 0.9 | −0.39 [−1.40, +0.66] | — | — | 0.465 |

Paired differences vs seeded top-p 0.9 at k = 3, 5, 8, 10: every interval includes 0 on both models (e.g. Qwen effk_nofloor
pass@10 +0.40 [−0.94, +1.74]; DeepSeek G_k 0.35 pass@10 −0.94 [−2.81, +0.94]).

Reading: the only contrast whose CI excludes 0 is Qwen G_k 0.05 − effk_nofloor (+0.94). With two control comparisons against
effk_nofloor (G_k 0.05 and top-p 0.9) a Holm correction on the permutation p-values gives about 0.052 and 0.083 — borderline, not
claimable; the exact sign test (0.015 → 0.030 doubled) would cross 0.05, so the verdict depends on the test chosen (the permutation
test uses the actual metric). The family and test were not pre-registered. G_k 0.05 was selected because it topped the older
unseeded Qwen CF-748 table (best-of-~18), so its advantage is plausibly inflated (seeded rerun is 0.52 pp lower). Reseeding the
same method moves pass@1 by 0.33–0.52 pp and Qwen pass@10 by up to ~1.5 pp (G_k 0.05: 79.55 unseeded vs 78.07 seeded). The
bootstrap CIs include within-task generation noise (it resamples realised per-task differences). G_k 0.05 vs top-p: no difference.

## 3. Execution timeouts and generation truncation (7,480 samples per config)

| model | config | Timeout samples (5 s/test sandbox) | timeout % | no `</think>` (truncated at cap) | termination % | mean tokens |
|---|---|---|---|---|---|---|
| Qwen | seeded effk_nofloor | 74 | 0.99 | **58** | 99.22 | 11,469 |
| Qwen | seeded top-p 0.9 | 82 | 1.10 | 11 | 99.85 | 11,326 |
| Qwen | seeded G_k 0.05 | 91 | 1.22 | 10 | 99.87 | 11,525 |
| DeepSeek | seeded effk_nofloor | 108 | 1.44 | **63** | 99.16 | 9,379 |
| DeepSeek | seeded top-p 0.9 | 101 | 1.35 | 5 | 99.93 | 9,503 |
| DeepSeek | seeded G_k 0.35 | 103 | 1.38 | 1 | 99.99 | 9,732 |

Execution-timeout differences are inside the documented ≤0.5 pp run-to-run load noise. The truncation excess is specific to
effk_nofloor (both models).

"Pass rate" below = pass@1 restricted to a task set: the mean over those tasks of `num_correct / 10` (the fraction of a task's 10
samples that passed all tests), i.e. total correct samples ÷ total samples over those tasks. It is not pass@10.

Where the effk_nofloor truncations are (raw records; `</think>` absent in the text):
- Spread over 40 (Qwen) / 39 (DeepSeek) tasks, mostly 1 sample per task (32 / 25 tasks); never all 10 (max 5 / 6 of 10).
  ≥3 truncated: 4 tasks (18 of 58 samples) / 5 tasks (20 of 63).
- Mostly hard tasks (pass rate on the affected tasks: 21.5% Qwen vs 63.3% overall; 10.3% DeepSeek vs 48.2%); the two models'
  affected sets overlap on 7 tasks (heavy tasks: 1, task 2432) — not a fixed set of "bad" tasks.
- On the same tasks top-p 0.9 / G_k truncate far less (Qwen 9 / 7 samples vs 58; DeepSeek 0 / 0 vs 63). Pass rates on those tasks
  (Qwen 22.0% top-p / 25.5% G_k 0.05 vs 21.5% effk_nofloor; DeepSeek 13.6% / 11.0% vs 10.3%) are only slightly higher and most
  affected tasks are unsolved by every config. Qwen G_k 0.05 is the highest: 102 correct of 400 samples vs 88 (top-p) and 86
  (effk_nofloor); G_k − top-p on these 40 tasks = +3.5 pp [−1.0, +8.2], G_k − effk_nofloor = +4.0 pp [−0.5, +8.8] (both include 0).
  Three tasks carry G_k's lead over top-p (265: 6 vs 1 correct; 1710: 4 vs 0; 1983: 3 vs 1); without them the net is +3 samples.
  The older unseeded runs show the same direction on these tasks (G_k 27.5% vs top-p 23.5%). This is a post-hoc subset and the set was
  chosen by effk_nofloor's truncations, so effk_nofloor's own rate on it is biased downward (selected on its own bad outcome);
  G_k vs top-p is unaffected by that selection. On the other 708 tasks the three configs are within 0.8 pp (effk 65.69, top-p 66.41,
  G_k 66.45).
- Contribution to the pass@1 gap from the affected tasks: Qwen −0.03 pp of −0.71 (vs top-p) and −0.21 of −0.94 (vs G_k 0.05);
  DeepSeek −0.17 and −0.04 (effk_nofloor is ahead on the other tasks). Truncation does not explain the Qwen gap.
- Validator repetition probe (last 200 chars repeated ≥3×): 0.63% of effk_nofloor Qwen samples vs 0.09% (top-p) / 0.05% (G_k 0.05).
  Unverified hypothesis: effk_nofloor can keep a single token on peaked steps (deterministic → loops); not traced per sample.

## 4. Provenance and caveats

- Qwen seeded top-p 0.9: merged `…/_cf_interview_748_seeded/Qwen--Qwen3-8B/…/temp_p0.9_think_t1.0_t1.0.jsonl`, sha256
  `df0f73f8f1221bf053929b4db27c29c4f3cdfbf47142fe7dd397d4fcff11017a` (halves `84cec36a…c317` even, `57305441…0ac7f2` odd; GPU2
  runs 2026-11-25..28, wrapper `DONE rc=0`). Validator: PASS-with-flags (the open flag was the per-task correctness comparison,
  closed after the eval: per-task correlation 0.967 with the old unseeded file, 511/748 identical correct counts; one benign duplicate
  trace on task 2183; 747/748 tasks fully distinct traces; repetition 0.09%).
- Qwen seeded G_k 0.05: merged `…/pless_renyi_think_t1.0_k0.05_t1.0.jsonl`, sha256
  `9aec9892387d4d8c46982e1392d03fb80b0d7b83d62f4b48d9be74b9063e2c17` (halves `76766031…c892` even, `1c42c028…bfe78` odd; GPU2 runs
  2026-11-28..12-01, both `DONE rc=0`, no resume). Validator: PASS-with-flags (748/748 tasks fully distinct traces; one trace
  matches the old unseeded file at a different position, task 2183, a trivial problem; merge helper sha `01a9fe1f…` is not the
  committed `scripts/cf748_merge_validate.py` (`824a1aaf…`, commit `d40302a`) — all seeded manifests share it, provenance of that
  exact version not traced).
- Records carry no `seed` field (seed 42 lives in launch_info/wrapper logs). Per-request seeds 42..51 were never observed at
  runtime; seeded batches use vLLM's PyTorch-native sampler (runtime-confirmed for top-p on DeepSeek via DEBUG logging).
- Each config is one seeded draw: contrasts of ~1 pp are at the edge of reseed noise.
- CodeBLEU write-back: six metrics files were backed up to `metrics/metrics_pre_codebleu_20261203/` before
  `add_self_codebleu_cached` added the per-task `self_*` fields (everything else byte-identical).
- MSI (RTX 4090 Laptop, 15.57 GiB usable) cannot run DeepSeek-R1-Distill-Llama-8B in bf16: measured CUDA OOM in vLLM 0.21.0's
  profiling pass (weights 14.96 GiB; 71.8 MiB free at the failure), with 0.95 utilisation, 4096 context, eager mode. The MSI runs
  small models only (Ministral 3B); DeepSeek controls belong on GPU2.

## 5. Seeded Qwen3-8B `pless_min2` (plain p-less threshold Σpᵢ² + min-2 survivor floor), added 2026-12-04

Same recipe as §1 (GPU2, runs 2026-12-01 17:11 IST → 12-04 16:41 / 17:35 IST, HEAD `4dcc707534d06f9e6770059812ec950e44539c00`,
runner sha256 `dd1178e4…bd84f`, seed 42, both halves `DONE rc=0`, no resume). Merged file
`…/_cf_interview_748_seeded/Qwen--Qwen3-8B/…/pless_min2_think_t1.0_t1.0.jsonl`, sha256
`7fd614ec722fbe955adbebaf58a264d72d3248c19c5d79fb29ae6124c54f3471` (halves `431b0105…ba6c` even, `d563087d…aef4ce` odd).

| config | pass@1 | pass@3 | pass@5 | pass@8 | pass@10 | cov@0.7 | exec timeouts | no `</think>` | termination % | mean tokens | cb_div (scored tasks) | cb_div (common-4, n=531) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| seeded pless_min2 | 63.85 | 73.01 | 75.83 | 77.94 | 78.88 | 60.70 | 94 (1.26%) | 14 | 99.81 | 11,426 | 0.4614 (557) | 0.4574 |
| seeded effk_nofloor | 63.33 | 72.86 | 75.52 | 77.50 | 78.34 | 60.83 | 74 (0.99%) | 58 | 99.22 | 11,469 | 0.4524 (557) | 0.4511 |
| seeded top-p 0.9 | 64.04 | 72.87 | 75.51 | 77.29 | 77.94 | 61.23 | 82 (1.10%) | 11 | 99.85 | 11,326 | 0.4592 (561) | 0.4556 |
| seeded G_k 0.05 | 64.26 | 73.10 | 75.59 | 77.36 | 78.07 | 61.63 | 91 (1.22%) | 10 | 99.87 | 11,525 | 0.4747 (559) | 0.4719 |
| unseeded plain p-less (older) | 57.87 | 69.21 | 72.18 | 74.07 | 74.73 | 54.14 | 58 (0.78%) | 1,211 | 83.81 | 13,879 | — | — |

(Common-subset `cb_div` values for effk_nofloor / top-p / G_k here use the four-config common set, so they differ slightly from §1's
three-config values 0.4509 / 0.4566 / 0.4729.)

Paired pass@1 contrasts of `pless_min2` (pp, task bootstrap 5000 / seed 42, 95% CI; permutation p on per-task correct counts):
vs seeded top-p 0.9 **−0.19 [−0.99, +0.61]** (127/136/485 better/worse/equal, p 0.670); vs seeded effk_nofloor **+0.52 [−0.33, +1.32]**
(150/116/482, p 0.234); vs seeded G_k 0.05 **−0.41 [−1.23, +0.40]** (124/134/490, p 0.338); vs UNSEEDED plain p-less **+5.98 [+4.89, +7.10]**
(267/69/412, p < 0.0001). Paired differences vs seeded top-p 0.9 at pass@3/5/8/10: +0.14 [−0.77, +1.07], +0.32 [−0.76, +1.40], +0.65 [−0.61, +1.93],
+0.94 [−0.53, +2.41] (all include 0).

Reading: `pless_min2` ties every seeded control on every metric. Its 14 unfinished samples (10 tasks, 1-2 per task) are control-like, not
effk_nofloor-like (58). The +5.98 pp over plain p-less (termination 83.81% → 99.81%) is large and far outside the 0.3-0.5 pp reseed noise, but
the baseline is an older UNSEEDED run whose vLLM build was not checked, so crediting it entirely to the floor needs a seeded plain-p-less rerun
on 0.32.0 (not run). Plausible mechanism (unverified hypothesis): the floor stops the deterministic looping state of peaked distributions.
Validator (raw records): PASS-with-flags — 748/748 tasks fully distinct traces; repetition probe 0.11% (effk_nofloor 0.63%, top-p 0.09%, G_k 0.05%,
unseeded plain p-less 16.08%); both logs contain `[sampler] method=pless_min2 -> … pless_min2_mask_logits`; flags: unseeded baseline (above), merge-helper
provenance (todos E36), per-request seeds not confirmed, cosmetic wording in the gpu0 launch note. CodeBLEU write-back for this file was done after backing up its
metrics JSON to `metrics/metrics_pre_codebleu_20261204/`.

DeepSeek-R1-Distill-Llama-8B `pless_min2` (todos A86): see §6.

## 6. Seeded DeepSeek-R1-Distill-Llama-8B `pless_min2`, added 2026-12-06

Same recipe as §1 (GPU2, `MAX_MODEL_LEN=40960`, runs 2026-12-04 18:18 IST → 12-06 18:50 / 19:04 IST, ~48.7 h per half, HEAD
`4dcc707534d06f9e6770059812ec950e44539c00`, seed 42, both halves `DONE rc=0`, no resume). Merged file
`…/_cf_interview_748_seeded/deepseek-ai--DeepSeek-R1-Distill-Llama-8B/…/pless_min2_think_t1.0_t1.0.jsonl`, sha256
`00a375ea1284d5766896c60a63a0f9dd95c1348435c7dd555241c0156e41daf6` (halves `ec56760b…1a03` even, `7f82b810…3c60` odd).

| config | pass@1 | pass@3 | pass@5 | pass@8 | pass@10 | cov@0.7 | exec timeouts | no end-of-think | termination % | mean tokens | cb_div (scored tasks) | cb_div (common-4, n=434) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| seeded pless_min2 | 46.62 | 59.90 | 64.17 | 67.42 | 68.85 | 40.51 | 81 (1.08%) | 26 | 99.65 | 9,559 | 0.4957 (465) | 0.4890 |
| seeded effk_nofloor | 48.24 | 61.68 | 65.87 | 68.93 | 70.19 | 42.25 | 108 (1.44%) | 63 | 99.16 | 9,379 | 0.4938 (482) | 0.4843 |
| seeded top-p 0.9 | 47.97 | 61.68 | 65.91 | 68.88 | 70.05 | 41.98 | 101 (1.35%) | 5 | 99.93 | 9,503 | 0.4999 (484) | 0.4900 |
| seeded G_k 0.35 | 47.58 | 60.85 | 64.86 | 67.85 | 69.12 | 42.91 | 103 (1.38%) | 1 | 99.99 | 9,732 | 0.5119 (473) | 0.5062 |
| unseeded plain p-less (older, mixed engines) | 38.25 | 51.58 | 56.11 | 59.64 | 61.10 | 33.56 | 24 (0.32%) | 3,515 | 53.01 | 18,141 | — | — |

Paired pass@1 contrasts of `pless_min2` (pp, task bootstrap 5000 / seed 42, 95% CI; permutation p on per-task correct counts):
vs seeded top-p 0.9 **−1.35 [−2.39, −0.33]** (165/207/376, p 0.012); vs seeded effk_nofloor **−1.62 [−2.62, −0.64]** (160/203/385, p 0.002);
vs seeded G_k 0.35 **−0.96 [−1.99, +0.11]** (173/185/390, p 0.075); vs UNSEEDED plain p-less **+8.37 [+7.03, +9.69]** (302/90/356, p < 0.0001).
Holm over the three seeded contrasts ≈ 0.006 (effk_nofloor), 0.024 (top-p), 0.075 (G_k) — family and test not pre-registered.
Versus seeded top-p 0.9 at higher k: pass@3 −1.78 [−2.95, −0.69], pass@5 −1.74 [−3.10, −0.47], pass@8 −1.46 [−3.14, +0.12], pass@10 −1.20 [−3.21, +0.67].

Cross-model summary of `pless_min2 − seeded top-p 0.9` (pass@1): Qwen3-8B −0.19 pp [−0.99, +0.61] (tie); DeepSeek-8B −1.35 pp [−2.39, −0.33]
(below). The floor repairs plain p-less on both models (Qwen +5.98, DeepSeek +8.37 vs the older unseeded plain p-less, which is not like-for-like) but
reaches the standard top-p 0.9 default only on Qwen. A "two-token floor is enough" claim is therefore not supported across both models. Unverified
hypothesis: the Σpᵢ² threshold prunes useful tokens at moderate-entropy steps on DeepSeek, where a floor of 2 does not help; not tested.

Validator (raw records): PASS-with-flags — 748/748 tasks fully distinct traces, no trace identical to any peer trace; `</think>` text check and
token-id (128014) check agree; repetition probe 0.35% (effk_nofloor 0.90%, top-p 0.05%, G_k 0.00%, unseeded plain p-less 46.91%); both logs contain
`[sampler] method=pless_min2 -> … pless_min2_mask_logits`; flags: near-cap token counts approximate (the local tokenizer class differs from the run's),
unseeded older plain-p-less baseline, cosmetic wrapper banner "Qwen3-8B". CodeBLEU write-back: metrics JSON backed up to
`metrics/metrics_pre_codebleu_20261206/`; scored tasks = tasks with ≥2 correct samples (465).
