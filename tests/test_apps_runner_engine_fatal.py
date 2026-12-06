"""bench.apps runner: a dead vLLM engine / CUDA OOM must abort the run non-zero (all models/methods).

Observed (2026-12-06 Ministral-8B pilot v2, GPU2): the EngineCore subprocess hit torch.OutOfMemoryError,
the engine died, and every remaining problem logged
``Error on problem_id=...: EngineCore encountered an issue. See stack trace (above) for the root cause.``
while the runner exited 0 with 1/5 and 3/5 records. Contract:
  * engine-death / CUDA-OOM exceptions (class name EngineDeadError / OutOfMemoryError, 'CUDA out of memory',
    'EngineCore encountered an issue', or 'EngineCore' + dead/died/terminated; searched along
    __cause__/__context__ up to 10 levels) -> '[FATAL] engine died ...' + SystemExit(3) immediately;
  * records written before the failure are kept; later problems are not attempted;
  * any other exception keeps the old swallow-and-continue behaviour.
Also: --max-num-batched-tokens N is forwarded to vllm.LLM; default passes nothing.
"""

from __future__ import annotations

import json

import pytest

from tests.test_apps_runner_golden_nonmistral import run_scenario

QWEN = "Qwen/Qwen3-8B"
PIDS = (11, 22, 33, 44)


class EngineDeadError(Exception):
    """Stand-in matched by class NAME (the runner must not import vllm to detect it)."""


class OutOfMemoryError(RuntimeError):
    pass


OBSERVED_MSG = "EngineCore encountered an issue. See stack trace (above) for the root cause."


def _records(tmp_path, model=QWEN):
    out = tmp_path / model.replace("/", "--") / "CODEFORCES_interview"
    return [json.loads(line) for f in sorted(out.glob("*.jsonl")) for line in f.read_text().splitlines()]


def _patch_generate(monkeypatch, fail_pid_exc: dict, attempts: list):
    """Wrap the real generator_vllm entry points: raise the mapped exception for a problem's prompt."""
    from bench import generator_vllm as gv

    def wrap(real):
        def inner(*a, **kw):
            prompt = kw["prompt_text"]
            attempts.append(prompt)
            for pid, exc in fail_pid_exc.items():
                if pid is None or f"Question {pid}?" in str(prompt):  # None = every call
                    raise exc
            return real(*a, **kw)
        return inner

    for name in ("generate_samples_vllm", "generate_samples_standard_vllm"):
        monkeypatch.setattr(gv, name, wrap(getattr(gv, name)))


def _wrapped(inner: BaseException, outer_cls=RuntimeError, msg="generation failed") -> BaseException:
    try:
        try:
            raise inner
        except BaseException:
            raise outer_cls(msg)
    except BaseException as e:
        return e


@pytest.mark.parametrize("exc", [
    EngineDeadError(OBSERVED_MSG),
    EngineDeadError("x"),
    RuntimeError(OBSERVED_MSG),
    OutOfMemoryError("CUDA out of memory. Tried to allocate 448.00 MiB."),
    RuntimeError("CUDA out of memory. Tried to allocate 448.00 MiB. GPU 0 has a total capacity of 23.52 GiB"),
    RuntimeError("EngineCore process died unexpectedly"),
    RuntimeError("the EngineCore is dead"),
    RuntimeError("EngineCore terminated"),
    _wrapped(EngineDeadError(OBSERVED_MSG)),
    _wrapped(OutOfMemoryError("boom"), ValueError, "outer"),
], ids=["dead-observed", "dead-classname", "observed-msg", "oom-class", "oom-msg", "died", "dead",
        "terminated", "dead-in-context", "oom-in-context"])
@pytest.mark.parametrize("method", [["--method", "pless"], ["--method", "temp", "--top-p", "0.9"]],
                         ids=["pless", "temp"])
def test_engine_death_aborts_nonzero(monkeypatch, tmp_path, capsys, exc, method):
    attempts: list = []
    _patch_generate(monkeypatch, {22: exc}, attempts)
    with pytest.raises(SystemExit) as ei:
        run_scenario(monkeypatch, tmp_path, QWEN, method, pids=PIDS)
    assert ei.value.code == 3
    assert [r["task_id"] for r in _records(tmp_path)] == [11]      # record before the failure kept
    assert len(attempts) == 2                                       # 33 / 44 never attempted
    out = capsys.readouterr().out
    assert "[FATAL] engine died" in out and "problem_id=22" in out and "1 records written" in out


def test_engine_death_aborts_ministral_path(monkeypatch, tmp_path, capsys):
    from tests.test_apps_runner_ministral import M8B, _run
    attempts: list = []
    _patch_generate(monkeypatch, {None: EngineDeadError(OBSERVED_MSG)}, attempts)  # ids-only prompts
    with pytest.raises(SystemExit) as ei:
        _run(monkeypatch, tmp_path, ["--method", "pless_effk_nofloor"])
    assert ei.value.code == 3 and len(attempts) == 1
    assert _records(tmp_path, M8B) == []
    assert "0 records written" in capsys.readouterr().out


@pytest.mark.parametrize("exc", [ValueError("bad sample"), RuntimeError("some other failure"),
                                 KeyError("engine")])
def test_ordinary_errors_keep_swallow_and_continue(monkeypatch, tmp_path, capsys, exc):
    attempts: list = []
    _patch_generate(monkeypatch, {22: exc}, attempts)
    got = run_scenario(monkeypatch, tmp_path, QWEN, ["--method", "pless"], pids=PIDS)
    assert [r["task_id"] for r in got["records"]] == [11, 33, 44]
    assert len(attempts) == 4
    out = capsys.readouterr().out
    assert "[FATAL]" not in out and "Error on problem_id=22" in out


# ---------------------------------------------------------------- --max-num-batched-tokens
def test_max_num_batched_tokens_default_not_passed(monkeypatch, tmp_path):
    got = run_scenario(monkeypatch, tmp_path, QWEN, ["--method", "pless"])
    assert "max_num_batched_tokens" not in got["llm_kwargs"]


def test_max_num_batched_tokens_reaches_llm(monkeypatch, tmp_path):
    got = run_scenario(monkeypatch, tmp_path, QWEN, ["--method", "pless", "--max-num-batched-tokens", "4096"])
    assert got["llm_kwargs"]["max_num_batched_tokens"] == 4096
