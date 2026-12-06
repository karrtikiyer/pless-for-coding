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


def _run(monkeypatch, tmp_path, extra, model=M8B, completion=COMPLETION):
    return run_scenario(monkeypatch, tmp_path, model, extra, completion=completion)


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

    class Tok:
        def apply_chat_template(self, messages, **kw):
            calls.append((messages, kw))
            return [1, 2, 3]

    prob = types.SimpleNamespace(question="Q?", starter_code="")
    prompt, prefix = format_prompt_apps_ministral(prob, Tok())
    assert prompt == [1, 2, 3] and prefix == ""
    (messages, kw), = calls
    assert messages == [{"role": "system", "content": MINISTRAL_SYSTEM_PROMPT},
                        {"role": "user", "content": _user_message(prob)}]
    assert kw["tokenize"] is True and kw["add_generation_prompt"] is True and kw["return_dict"] is False


def test_prompt_builder_rejects_non_token_output():
    import types
    from bench.apps.prompts import format_prompt_apps_ministral

    class Tok:
        def apply_chat_template(self, messages, **kw):
            return "a string"

    with pytest.raises(TypeError):
        format_prompt_apps_ministral(types.SimpleNamespace(question="Q", starter_code=""), Tok())


# ---------------------------------------------------------------- end to end (fake vllm)
def test_e2e_ministral_pless_seed(monkeypatch, tmp_path):
    from bench.apps.ministral import MINISTRAL_SYSTEM_PROMPT
    got = _run(monkeypatch, tmp_path, ["--method", "pless", "--seed", "42"])
    assert got["file"] == "pless_think_t1.0_t1.0.jsonl"
    # prompt: one direct-token render per task, with the Ministral system prompt; no string round trip
    assert len(got["chat_calls"]) == 2
    for call in got["chat_calls"]:
        assert call["messages"][0] == {"role": "system", "content": MINISTRAL_SYSTEM_PROMPT}
        assert call["kwargs"]["tokenize"] is True and call["kwargs"]["return_dict"] is False
    assert all(isinstance(p, dict) and isinstance(p["prompt_token_ids"], list) for p in got["prompts"])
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
