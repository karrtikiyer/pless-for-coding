"""bench.apps runner: Mistral reasoning path (Ministral-3 *-Reasoning-2512) for the CF-748 pipeline.

Contract (mirrors scripts/run_pless_variants_ministral_3b_lcb_cuda.py, which is NOT modified):
  * Auto-selected for model ids containing 'ministral' (case-insensitive); every other model stays on the
    old path (pinned byte-for-byte by tests/test_apps_runner_golden_nonmistral.py).
  * Prompt: MINISTRAL_SYSTEM_PROMPT (same text as the LCB runner's constant) + the APPS user message,
    rendered by apply_chat_template(tokenize=True, return_dict=False) -> token ids handed straight to vLLM
    (no tokenize=False string round trip; the LCB runner's "Third smoke-test finding").
  * Generation: skip_special_tokens=False and think_end_marker='[/THINK]'; samples stripped after the last
    '[/THINK]', samples_with_thinking keeps the raw trace.
  * Engine: limit_mm_per_prompt={'image': 0} (text-only) unless --keep-vision; VLLM_DISABLE_COMPILE_CACHE
    defaults to 1 in this mode.
"""

from __future__ import annotations

import ast
import os
import sys
from pathlib import Path

import pytest

from tests.test_apps_runner_golden_nonmistral import run_scenario

REPO = Path(__file__).resolve().parent.parent
LCB_RUNNER = REPO / "scripts" / "run_pless_variants_ministral_3b_lcb_cuda.py"
M8B = "mistralai/Ministral-3-8B-Reasoning-2512"
COMPLETION = "[THINK]reason</think>more[/THINK]\nprint(2)"


def _lcb_runner_system_prompt() -> str:
    """Evaluate MINISTRAL_SYSTEM_PROMPT from the LCB runner source WITHOUT importing it
    (importing calls bench.pless_variants_vllm.register() / bench.topnsigma_vllm.register())."""
    tree = ast.parse(LCB_RUNNER.read_text())
    wanted = {"_MINISTRAL_REASONING_INSTRUCTIONS", "MINISTRAL_SYSTEM_PROMPT"}
    body = [n for n in tree.body if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id in wanted for t in n.targets)]
    assert len(body) == 2
    ns: dict = {}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(LCB_RUNNER), "exec"), {}, ns)
    return ns["MINISTRAL_SYSTEM_PROMPT"]


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("VLLM_DISABLE_COMPILE_CACHE", raising=False)


# Marker ids as in the real Ministral-3 vocab ([THINK]=34, [/THINK]=35; [SYSTEM_PROMPT]=17 per the
# rendered 3B prompt `<s>[SYSTEM_PROMPT]...` -> ids [1, 17, ...]).
MARKERS = {"[INST]": 3, "[/INST]": 4, "[SYSTEM_PROMPT]": 17, "[/SYSTEM_PROMPT]": 18,
           "[THINK]": 34, "[/THINK]": 35}
HF_IDS = [1, 17, 100, 1058, 34, 16994, 101, 35, 102, 18, 3, 200, 4]
# vLLM MistralTokenizer behaviour seen on GPU2: [THINK]/[/THINK] inside the system prompt become text pieces.
PLAIN_TEXT_IDS = [1, 17, 100, 1058, 29077, 12001, 57142, 1093, 101, 29077, 1047, 12001, 57142, 1093,
                  102, 18, 3, 200, 4]


class HFLikeTok:
    """HF-style fake: renders the reasoning markers inside the system prompt as special tokens."""
    unk_token_id = 0

    def __init__(self, ids=None, calls=None):
        self.ids = list(HF_IDS if ids is None else ids)
        self.calls = [] if calls is None else calls

    def convert_tokens_to_ids(self, tok):
        return MARKERS.get(tok, self.unk_token_id)

    def apply_chat_template(self, messages, **kw):
        self.calls.append({"messages": messages, "kwargs": kw})
        return list(self.ids)


class MistralTokenizerLike(HFLikeTok):
    """vLLM MistralTokenizer-style fake: markers rendered as plain-text pieces."""

    def __init__(self, calls=None):
        super().__init__(PLAIN_TEXT_IDS, calls)


def _run(monkeypatch, tmp_path, extra, model=M8B, completion=COMPLETION, hf_tok=None):
    """Run the runner with transformers.AutoTokenizer.from_pretrained stubbed by an HF-like fake.

    The capture gains ``hf_calls`` (apply_chat_template calls on the HF prompt tokenizer) and
    ``hf_loads`` (model ids passed to AutoTokenizer.from_pretrained); ``chat_calls`` stays the ENGINE
    tokenizer's calls.
    """
    import transformers
    hf_calls, hf_loads = [], []
    tok = hf_tok or HFLikeTok(calls=hf_calls)
    if hf_tok is not None:
        hf_calls = tok.calls

    def fake_from_pretrained(model_id, *a, **kw):
        hf_loads.append(model_id)
        return tok

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", fake_from_pretrained)
    got = run_scenario(monkeypatch, tmp_path, model, extra, completion=completion)
    got["hf_calls"], got["hf_loads"] = hf_calls, hf_loads
    return got


# ---------------------------------------------------------------- shared constants / selection
def test_system_prompt_identical_to_lcb_runner_constant():
    from bench.apps.ministral import MINISTRAL_SYSTEM_PROMPT
    assert MINISTRAL_SYSTEM_PROMPT == _lcb_runner_system_prompt()
    assert "[THINK]" in MINISTRAL_SYSTEM_PROMPT and "[/THINK]" in MINISTRAL_SYSTEM_PROMPT


def test_marker_matches_eval_think_markers():
    from bench.apps.ministral import MINISTRAL_THINK_END_MARKER
    from bench.eval.think_markers import resolve_think_end_marker
    assert MINISTRAL_THINK_END_MARKER == "[/THINK]" == resolve_think_end_marker(M8B)


@pytest.mark.parametrize("model,expected", [
    (M8B, True), ("mistralai/Ministral-3-3B-Reasoning-2512", True), ("someone/MINISTRAL-x", True),
    ("Qwen/Qwen3-8B", False), ("deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", False),
    ("mistralai/Mistral-7B-Instruct-v0.3", False), ("mistralai/Codestral-22B-v0.1", False),
])
def test_is_ministral_model(model, expected):
    from bench.apps.ministral import is_ministral_model
    assert is_ministral_model(model) is expected


# ---------------------------------------------------------------- prompt builder
def test_prompt_builder_uses_direct_token_path_and_system_prompt():
    import types
    from bench.apps.ministral import MINISTRAL_SYSTEM_PROMPT
    from bench.apps.prompts import _user_message, format_prompt_apps_ministral
    calls = []

    prob = types.SimpleNamespace(question="Q?", starter_code="")
    prompt, prefix = format_prompt_apps_ministral(prob, HFLikeTok(calls=calls))
    assert prompt == HF_IDS and prefix == ""
    (call,), = [calls]
    messages, kw = call["messages"], call["kwargs"]
    assert messages == [{"role": "system", "content": MINISTRAL_SYSTEM_PROMPT},
                        {"role": "user", "content": _user_message(prob)}]
    assert kw["tokenize"] is True and kw["add_generation_prompt"] is True and kw["return_dict"] is False


def test_prompt_builder_rejects_non_token_output():
    import types
    from bench.apps.prompts import format_prompt_apps_ministral

    class Tok(HFLikeTok):
        def apply_chat_template(self, messages, **kw):
            return "a string"

    with pytest.raises(TypeError):
        format_prompt_apps_ministral(types.SimpleNamespace(question="Q", starter_code=""), Tok())


# ---------------------------------------------------------------- marker guard
def test_guard_passes_hf_like_rendering():
    from bench.apps.ministral import check_ministral_prompt_ids
    check_ministral_prompt_ids(HF_IDS, HFLikeTok())   # no raise


def test_guard_raises_when_markers_rendered_as_plain_text():
    from bench.apps.ministral import check_ministral_prompt_ids
    with pytest.raises(RuntimeError) as ei:
        check_ministral_prompt_ids(PLAIN_TEXT_IDS, MistralTokenizerLike())
    msg = str(ei.value)
    assert "plain text" in msg and "MistralTokenizerLike" in msg


def test_prompt_builder_raises_for_mistral_tokenizer_like():
    import types
    from bench.apps.prompts import format_prompt_apps_ministral
    with pytest.raises(RuntimeError):
        format_prompt_apps_ministral(types.SimpleNamespace(question="Q", starter_code=""),
                                     MistralTokenizerLike())


@pytest.mark.parametrize("ids", [
    [i for i in HF_IDS if i != 17],                       # no [SYSTEM_PROMPT]
    HF_IDS + [3, 9, 4],                                   # two [INST] / [/INST]
    HF_IDS + [34],                                        # two [THINK]
    [i for i in HF_IDS if i != 35],                       # no [/THINK]
])
def test_guard_requires_exactly_one_of_each_marker(ids):
    from bench.apps.ministral import check_ministral_prompt_ids
    with pytest.raises(RuntimeError):
        check_ministral_prompt_ids(ids, HFLikeTok())


def test_guard_raises_when_marker_resolves_to_unk():
    from bench.apps.ministral import check_ministral_prompt_ids

    class NoThinkVocab(HFLikeTok):
        def convert_tokens_to_ids(self, tok):
            return self.unk_token_id if tok == "[THINK]" else MARKERS[tok]

    with pytest.raises(RuntimeError):
        check_ministral_prompt_ids(HF_IDS, NoThinkVocab())


# ---------------------------------------------------------------- prompt tokenizer loader
def test_load_prompt_tokenizer_passes_fix_mistral_regex(monkeypatch):
    """GPU2 (transformers 5.19.0): default AutoTokenizer -> MistralCommonBackend (plain-text markers);
    fix_mistral_regex=True -> TokenizersBackend, identical ids to the local 5.3.0 reference."""
    import transformers
    from bench.apps.ministral import load_prompt_tokenizer
    calls = []
    sentinel = object()

    def fake(model_id, *a, **kw):
        calls.append((model_id, a, kw))
        return sentinel

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", fake)
    assert load_prompt_tokenizer(M8B) is sentinel
    assert calls == [(M8B, (), {"fix_mistral_regex": True})]   # no local_files_only: HF_HUB_OFFLINE governs


def test_load_prompt_tokenizer_rejected_kwarg_is_loud(monkeypatch):
    import transformers
    from bench.apps.ministral import load_prompt_tokenizer

    def fake(model_id, *a, **kw):
        raise TypeError("unexpected keyword argument 'fix_mistral_regex'")

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", fake)
    with pytest.raises(RuntimeError, match="fix_mistral_regex"):
        load_prompt_tokenizer(M8B)


def test_load_prompt_tokenizer_transformers_530_duplicate_kwarg_bug_falls_back_loudly(monkeypatch, capsys):
    """transformers 5.3.0 (local uv.lock) raises 'got multiple values for keyword argument
    fix_mistral_regex' from TokenizersBackend._patch_mistral_regex; its default load is already the
    TokenizersBackend rendering (hash-identical to GPU2's fix_mistral_regex=True, see the real-tokenizer
    test). Only that exact error falls back, with a printed WARNING; the marker guard still runs per prompt."""
    import transformers
    from bench.apps.ministral import load_prompt_tokenizer
    calls, sentinel = [], object()

    def fake(model_id, *a, **kw):
        calls.append(kw)
        if "fix_mistral_regex" in kw:
            raise TypeError("TokenizersBackend._patch_mistral_regex() got multiple values for keyword "
                            "argument 'fix_mistral_regex'")
        return sentinel

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", fake)
    assert load_prompt_tokenizer(M8B) is sentinel
    assert calls == [{"fix_mistral_regex": True}, {}]
    assert "WARNING" in capsys.readouterr().out


def test_guard_message_hints_fix_mistral_regex():
    from bench.apps.ministral import check_ministral_prompt_ids
    with pytest.raises(RuntimeError, match=r"AutoTokenizer\.from_pretrained\(model, fix_mistral_regex=True\)"):
        check_ministral_prompt_ids(PLAIN_TEXT_IDS, MistralTokenizerLike())


# ---------------------------------------------------------------- real 8B tokenizer (skip if not cached)
_HF_HUB = Path(os.environ.get("HF_HUB_CACHE") or Path.home() / ".cache" / "huggingface" / "hub")
_M8B_CACHE = _HF_HUB / "models--mistralai--Ministral-3-8B-Reasoning-2512"


@pytest.mark.skipif(not _M8B_CACHE.exists(), reason="Ministral-3-8B-Reasoning-2512 tokenizer not cached")
def test_real_8b_tokenizer_prompts_cf748_golden(monkeypatch):
    import hashlib
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    from bench.apps.dataset import load_apps
    from bench.apps.ministral import check_ministral_prompt_ids, load_prompt_tokenizer
    from bench.apps.prompts import format_prompt_apps_ministral
    # The runner's own loader (+ local_files_only so this test never touches the network).
    tok = load_prompt_tokenizer(M8B, local_files_only=True)
    # (n_tokens, sha256(str(ids))[:16]) — measured on GPU2 (transformers 5.19.0, fix_mistral_regex=True)
    # and identical to the local transformers 5.3.0 reference.
    expected = {54: (583, "7900f1dd3a675da0"), 332: (1198, "f5e5084de3e7ad07"),
                2083: (2023, "cd005241383aea32"), 2330: (1067, "2790f933342366d0")}
    probs = {p.problem_id: p for p in load_apps(source="CODEFORCES", difficulty="interview")
             if p.problem_id in expected}
    for pid, (n, h) in expected.items():
        ids, _ = format_prompt_apps_ministral(probs[pid], tok)   # runs check_ministral_prompt_ids
        assert (len(ids), hashlib.sha256(str(ids).encode()).hexdigest()[:16]) == (n, h), pid
        check_ministral_prompt_ids(ids, tok)


# ---------------------------------------------------------------- end to end (fake vllm)
def test_e2e_ministral_pless_seed(monkeypatch, tmp_path):
    from bench.apps.ministral import MINISTRAL_SYSTEM_PROMPT
    got = _run(monkeypatch, tmp_path, ["--method", "pless", "--seed", "42"])
    assert got["file"] == "pless_think_t1.0_t1.0.jsonl"
    # prompt: one direct-token render per task, with the Ministral system prompt; no string round trip
    # prompt tokenizer = HF AutoTokenizer for the model, loaded once; engine tokenizer never renders
    assert got["hf_loads"] == [M8B]
    assert got["chat_calls"] == []
    assert len(got["hf_calls"]) == 2
    for call in got["hf_calls"]:
        assert call["messages"][0] == {"role": "system", "content": MINISTRAL_SYSTEM_PROMPT}
        assert call["kwargs"]["tokenize"] is True and call["kwargs"]["return_dict"] is False
    assert got["prompts"] == [{"prompt_token_ids": HF_IDS}] * 2
    # generation kwargs
    assert len(got["sampling_params"]) == 2
    for sp in got["sampling_params"]:
        assert sp["seed"] == 42 and sp["skip_special_tokens"] is False
        cfg = sp["extra_args"]["pless_split"]
        assert cfg["sampler_think"] == cfg["sampler_code"] == "pless"
        assert cfg["think_end_id"] is None   # '[/THINK]' is multi-token here (as for the real tokenizer)
    # engine kwargs
    assert got["llm_kwargs"]["limit_mm_per_prompt"] == {"image": 0}
    assert os.environ.get("VLLM_DISABLE_COMPILE_CACHE") == "1"
    # records
    assert [r["task_id"] for r in got["records"]] == [11, 22]
    for r in got["records"]:
        assert r["model"] == M8B
        assert r["samples"] == ["print(2)"] * 3
        assert r["samples_with_thinking"] == [COMPLETION] * 3
        assert r["think_end_marker"] == "[/THINK]"


def test_e2e_plain_text_marker_tokenizer_fails_loud(monkeypatch, tmp_path):
    """If the prompt tokenizer renders [THINK] as text, the run must not silently write records."""
    with pytest.raises((RuntimeError, SystemExit)):
        _run(monkeypatch, tmp_path, ["--method", "pless"], hf_tok=MistralTokenizerLike())


def test_e2e_engine_kwargs_pass_through_for_4090(monkeypatch, tmp_path):
    got = _run(monkeypatch, tmp_path, ["--method", "pless", "--max-model-len", "34900",
                                       "--gpu-memory-utilization", "0.97"])
    kw = got["llm_kwargs"]
    assert (kw["dtype"], kw["max_model_len"], kw["gpu_memory_utilization"]) == ("bfloat16", 34900, 0.97)
    assert kw["limit_mm_per_prompt"] == {"image": 0}


def test_e2e_existing_compile_cache_env_not_overridden(monkeypatch, tmp_path):
    monkeypatch.setenv("VLLM_DISABLE_COMPILE_CACHE", "0")
    _run(monkeypatch, tmp_path, ["--method", "pless"])
    assert os.environ["VLLM_DISABLE_COMPILE_CACHE"] == "0"


def test_e2e_keep_vision_drops_limit(monkeypatch, tmp_path):
    got = _run(monkeypatch, tmp_path, ["--method", "pless", "--keep-vision"])
    assert "limit_mm_per_prompt" not in got["llm_kwargs"]
    assert all(sp["skip_special_tokens"] is False for sp in got["sampling_params"])


@pytest.mark.parametrize("extra,sampler", [
    (["--method", "pless_min2"], "pless_min2"),
    (["--method", "pless_effk_nofloor"], "pless_effk_nofloor"),
    (["--method", "pless"], "pless"),
    (["--method", "pless_renyi", "--renyi-k", "0.1"], "pless_renyi"),
])
def test_e2e_custom_sampler_methods(monkeypatch, tmp_path, extra, sampler):
    got = _run(monkeypatch, tmp_path, extra + ["--seed", "7"])
    for sp in got["sampling_params"]:
        assert sp["seed"] == 7 and sp["skip_special_tokens"] is False
        assert sp["extra_args"]["pless_split"]["sampler_think"] == sampler
    assert all(r["samples"] == ["print(2)"] * 3 for r in got["records"])


def test_e2e_temp_top_p_native(monkeypatch, tmp_path):
    got = _run(monkeypatch, tmp_path, ["--method", "temp", "--top-p", "0.9", "--seed", "7"])
    assert got["file"] == "temp_p0.9_think_t1.0_t1.0.jsonl"
    for sp in got["sampling_params"]:
        assert "extra_args" not in sp
        assert (sp["top_p"], sp["top_k"], sp["temperature"]) == (0.9, -1, 1.0)
        assert sp["seed"] == 7 and sp["skip_special_tokens"] is False
    assert all(r["samples"] == ["print(2)"] * 3 and r["top_p"] == 0.9 for r in got["records"])


def test_e2e_mistral_reasoning_off_restores_old_path(monkeypatch, tmp_path):
    got = _run(monkeypatch, tmp_path, ["--method", "pless", "--mistral-reasoning", "off",
                                       "--treat-as-instruct"])
    assert got["hf_loads"] == [] and got["hf_calls"] == []
    assert all(c["kwargs"]["tokenize"] is False for c in got["chat_calls"])
    assert all(c["messages"][0]["content"].startswith("You are a helpful coding assistant")
               for c in got["chat_calls"])
    assert all(sp["skip_special_tokens"] is True for sp in got["sampling_params"])
    assert "limit_mm_per_prompt" not in got["llm_kwargs"]
    assert "VLLM_DISABLE_COMPILE_CACHE" not in os.environ
    assert all("think_end_marker" not in r for r in got["records"])


def test_e2e_qwen_does_not_touch_compile_cache_env(monkeypatch, tmp_path):
    _run(monkeypatch, tmp_path, ["--method", "pless"], model="Qwen/Qwen3-8B")
    assert "VLLM_DISABLE_COMPILE_CACHE" not in os.environ


# ---------------------------------------------------------------- parse-time guards (Ministral mode only)
BASE = ["bench.apps", "--model", M8B, "--source", "CODEFORCES", "--difficulty", "interview",
        "--backend", "vllm", "--enable-thinking"]


@pytest.mark.parametrize("argv", [
    [a for a in BASE if a != "--enable-thinking"] + ["--method", "pless"],
    [a if a != "vllm" else "hf" for a in BASE] + ["--method", "pless"],
    BASE + ["--method", "split", "--sampler-think", "pless", "--temp-think", "1.0",
            "--sampler-code", "pless", "--temp-code", "1.0"],
    BASE + ["--method", "pless", "--force-think-on-loop"],
    BASE + ["--method", "pless", "--prompt-format", "cot-prefill"],
    BASE + ["--method", "pless", "--scaffold-file", "x.jsonl"],
    BASE + ["--method", "pless", "--paper-replica-model", "x/y"],
], ids=["no-thinking", "hf", "split", "loop-force", "cot-prefill", "scaffold", "paper-replica"])
def test_unsupported_combinations_rejected(monkeypatch, capsys, argv):
    monkeypatch.setattr(sys, "argv", argv)
    from bench.apps.runner import parse_args
    with pytest.raises(SystemExit) as ei:
        parse_args()
    assert ei.value.code == 2
    assert "Ministral" in capsys.readouterr().err


def test_mode_resolution(monkeypatch):
    from bench.apps.runner import _use_mistral_reasoning, parse_args
    monkeypatch.setattr(sys, "argv", BASE + ["--method", "pless"])
    assert _use_mistral_reasoning(parse_args()) is True
    monkeypatch.setattr(sys, "argv", BASE + ["--method", "pless", "--mistral-reasoning", "off"])
    assert _use_mistral_reasoning(parse_args()) is False
    q = ["--model" if a == "--model" else ("Qwen/Qwen3-8B" if a == M8B else a) for a in BASE]
    monkeypatch.setattr(sys, "argv", q + ["--method", "pless"])
    assert _use_mistral_reasoning(parse_args()) is False
