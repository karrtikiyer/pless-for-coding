# Ministral-3-8B-Reasoning-2512 on CF-748 — setup, pilots, launch (2026-12-06/07)

Status: setup only. **No Ministral-8B results exist yet** (chain launched 2026-12-07 07:10 IST; todos A88). Every number below was measured during setup/pilots; nothing here is a result claim about decoders.

## 1. Run design

| Item | Value |
|---|---|
| Model | `mistralai/Ministral-3-8B-Reasoning-2512` (Mistral3ForConditionalGeneration; 34 layers, 8 KV heads, head_dim 128 → 136 KiB KV/token) |
| Data | APPS Codeforces-interview, 748 tasks, n=10 samples, thinking ON, T=1.0, top_p=1, top_k=0, seed 42, vLLM 0.32.0 |
| Generation cap | 32,768 new tokens; `MAX_MODEL_LEN` 34,900 (max prompt 2,023 tokens + 32,768 = 34,791) |
| Hardware | GPU2, 2× RTX 4090: even/odd halves by sorted-id position (`data/cf748_split/`), 374 tasks per half |
| Engine | text-only (`limit_mm_per_prompt={"image":0}`), `GPU_MEM_UTIL` 0.96, `VLLM_DISABLE_COMPILE_CACHE=1` |
| Arms launched | `pless_effk_nofloor`, then `pless_min2` (chain `~/wt/scratch/ministral8b_cf748_chain.sh`) |
| Arms deferred | seeded top-p 0.9, plain `pless` (todos A89) |
| Pins | HEAD `9003c977ba57cdbd12321539d7f78d30ac832523`, runner sha256 `2d1f9ed6609be2d91e7bb4aba734a05c3913cd3d28a0bb323880b99e1486f6d5` |

Parity with the Qwen3-8B / DeepSeek-8B CF-748 arms: dataset, n, T, top-p/top-k, seed, cap, thinking mode and decoder implementations are the same. Differences that cannot be avoided: model-specific system prompt and think markers (`[THINK]`/`[/THINK]`), text-only engine, max_model_len 34,900 instead of 40,960 (Ministral's longer prompt budget was not needed; the KV pool is shared by in-flight tokens, so the context-length setting does not change sampling — the greedy output hash was identical for max_model_len 34,900 and 38,000).

## 2. Prompt-rendering bug (found and fixed before launch)

vLLM 0.32.0 `engine.get_tokenizer()` is `MistralTokenizer` (mistral_common). It renders `[THINK]` / `[/THINK]` inside the system prompt as plain text; the HF jinja chat template renders them as control tokens (ids 34/35).

First-token probability of `[THINK]` (engine render vs HF render):

| Model | Tasks 2330 / 332 / 54, engine render | HF render |
|---|---|---|
| 8B | 0.0000 on all three | 1.0000 |
| 3B | 0.921 / 0.970 / 0.967 | 1.0000 |

Fix (todos E40): HF `AutoTokenizer.from_pretrained(..., fix_mistral_regex=True)` (→ `TokenizersBackend` on GPU2), token ids passed to the engine, and a guard requiring exactly one id each of [THINK], [/THINK], [SYSTEM_PROMPT], [INST], [/INST]. On GPU2 (transformers 5.19.0) the default load returns `MistralCommonBackend` (plain-text markers; 588/1203/1072/2028 tokens for tasks 54/332/2330/2083) while the kwarg gives the correct render (583/1198/1067/2023 tokens). Consequence for the 3B LCB results: todos E41.

## 3. Fit smoke (text-only)

- Weights: 16.74 GiB with the vision tower, 15.94 GiB text-only.
- Text-only at 0.97 gave KV pool 38.9k–41.0k tokens (1.12×–1.18× one max-length sequence); with vision at 0.96 the KV pool was 3.54 GiB, not enough for 34,900.
- A stale AOT compile-cache entry written by a vision-enabled run crashed the next text-only run (`'NoneType' object has no attribute 'size'`) → `VLLM_DISABLE_COMPILE_CACHE=1`.
- Preemption/recompute prefill (8192 × 28672 × 2 B ≈ 448 MiB scratch) is what made 0.97 unsafe at 38,000 (see pilot v2).

## 4. Pilots (5 tasks × 3 samples per arm; tasks 54, 332, 2083, 2330, 2582)

| Pilot | Config | Outcome |
|---|---|---|
| v1 | engine-rendered prompt (plain-text markers) | FAIL: only 2/15 samples started with [THINK] per arm → prompt fix (§2) |
| v2 | HF prompt, 0.97 / 38,000 | CUDA OOM during generation; runner logged one error per task and **exited 0** (wrapper said DONE rc=0 with 1/5 and 3/5 records) → fail-fast fix (`ENGINE_FATAL_EXIT_CODE=3`), 0.96 / 34,900 |
| v3 | HF prompt, 0.96 / 34,900 | PASS: 5/5 tasks both arms, all 15 samples per arm start with [THINK]; exactly one [THINK]/[/THINK] pair in 10 (top-p) and 11 (effk_nofloor) of 15 samples, the rest hit the cap; no OOM |

Pilot v3 measurements (top-p 0.9 arm / effk_nofloor arm): samples at the 32,768 cap 5/15 and 4/15 (all 3 samples of task 2582 hit the cap in both arms; cap hits otherwise task 332 ×2 for top-p, task 2330 ×1 for effk_nofloor), mean generated tokens 22,117 / 19,004, termination 66.7% / 73.3%, pass@1 0.667 / 0.733 (15 samples each), throughput ~83–85 tok/s per GPU (earlier pilot reading). KV pool 5.09 GiB / 39,234 tokens (1.12×).

Tiny samples: these numbers establish that the pipeline works, not anything about decoder quality.

## 5. Cost estimate

~85 tok/s per GPU at ~20k tokens/sample → 748 × 10 samples over 2 GPUs ≈ 7–9 days per arm. **This is an estimate extrapolated from a 15-sample pilot and has been optimistic before.** Two arms ≈ 2 weeks; all four ≈ 4–5 weeks, which is why only two were launched.

## 6. Operation

- Chain log `~/pless-for-coding/logs/cf748_ministral8b_chain.log`; wrappers write `WRAPPER START/DONE rc=0/FAILED` to `logs/cf748_effk_nofloor_ministral-3-8b-reasoning-2512_<arm>_gpu<g>.log`.
- An arm counts as complete only when both halves report `DONE rc=0` with 374 records each; otherwise the chain stops (no resume, no overwrite).
- Pause: `touch ~/pless-for-coding/logs/cf748_ministral8b_chain.STOP`.
- After an arm: scp + sha256, merge with the CF-748 merge helper (provenance open, todos E36), validator, **local** eval on the Mac (tokenizer issue, CLAUDE.md gotcha 9), CodeBLEU, then paired contrasts with the same bootstrap/permutation protocol as the Qwen/DeepSeek analyses.
