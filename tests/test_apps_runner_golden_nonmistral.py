"""Golden pin: bench.apps runner behaviour for NON-Ministral models (Qwen3-8B, DeepSeek-R1-Distill).

The golden file ``tests/golden/apps_runner_nonmistral_golden.json`` was captured from the UNMODIFIED
runner (branch feat/cf748-ministral @ 441d968, before the Ministral reasoning path was added) by running
this module with ``APPS_GOLDEN_REGEN=1``. Every scenario records, end to end through the real
``bench.apps.prompts.format_prompt_apps_instruct`` + real ``bench.generator_vllm`` (fake ``vllm``):

  * every ``tokenizer.apply_chat_template`` call (messages + kwargs),
  * every prompt handed to ``engine.generate`` and every ``SamplingParams`` kwarg set,
  * the ``vllm.LLM(...)`` constructor kwargs (logits-processor classes reduced to their names),
  * the output file name and the JSONL records (timestamp dropped).

Any byte-level change for these models fails this test. Do NOT regenerate the golden to make a change
pass unless the change to the non-Ministral path is intended and reviewed.
"""

from __future__ import annotations

import enum
import json
import os
import sys
import types
from pathlib import Path

import pytest

GOLDEN = Path(__file__).parent / "golden" / "apps_runner_nonmistral_golden.json"
MODELS = ["Qwen/Qwen3-8B", "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"]
SCENARIOS = {
    "pless_seed": ["--method", "pless", "--seed", "42"],
    "temp_top_p_0.9": ["--method", "temp", "--top-p", "0.9"],
    "pless_min2_seed": ["--method", "pless_min2", "--seed", "42"],
    "pless_effk_nofloor": ["--method", "pless_effk_nofloor"],
    "renyi_k0.1": ["--method", "pless_renyi", "--renyi-k", "0.1"],
    "split": ["--method", "split", "--sampler-think", "pless", "--temp-think", "1.0",
              "--sampler-code", "pless", "--temp-code", "1.0"],
    "engine_kwargs": ["--method", "pless", "--max-model-len", "34900", "--gpu-memory-utilization", "0.97"],
    "no_thinking": ["NO_THINK", "--method", "pless"],
}
FAKE_COMPLETION = "[THINK]r[/THINK]x</think>\nprint(1)"


class RecTok:
    """Fake tokenizer: records apply_chat_template calls; deterministic render."""

    def __init__(self, log):
        self.log = log

    def apply_chat_template(self, messages, **kw):
        self.log.append({"messages": messages, "kwargs": {k: kw[k] for k in sorted(kw)}})
        rendered = json.dumps({"m": messages, "k": {k: kw[k] for k in sorted(kw)}}, sort_keys=True)
        if kw.get("tokenize"):
            return [ord(c) for c in rendered[:64]]
        return rendered

    def encode(self, s, add_special_tokens=False):
        return [151668] if s == "</think>" else [ord(c) for c in s]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids)


def install_fake_vllm(monkeypatch, state, completion=FAKE_COMPLETION):
    vllm = types.ModuleType("vllm")
    sp_mod = types.ModuleType("vllm.sampling_params")
    v1 = types.ModuleType("vllm.v1")
    v1s = types.ModuleType("vllm.v1.sample")
    lp = types.ModuleType("vllm.v1.sample.logits_processor")

    class SamplingParams:
        def __init__(self, **kw):
            self.__dict__.update(kw)
            self.kw = kw

    class LogitsProcessor:
        pass

    class MoveDirectionality(enum.Enum):
        UNIDIRECTIONAL = 0
        SWAP = 1

    class _Out:
        def __init__(self, text):
            self.text = text
            self.token_ids = [ord(c) for c in text]

    tok = RecTok(state["chat_calls"])

    class LLM:
        def __init__(self, **kw):
            state["llm_kwargs"] = kw

        def get_tokenizer(self):
            return tok

        def generate(self, prompts, sp, use_tqdm=False):
            if "extra_args" in sp.kw:  # standard (native) SamplingParams carry no extra_args
                for cls in state["llm_kwargs"].get("logits_processors") or []:
                    cls.validate_params(sp)
            state["prompts"].append(prompts[0])
            state["sps"].append(sp)
            return [types.SimpleNamespace(outputs=[_Out(completion) for _ in range(sp.n)])]

    vllm.SamplingParams, vllm.LLM = SamplingParams, LLM
    vllm.TokensPrompt = lambda prompt_token_ids: {"prompt_token_ids": prompt_token_ids}
    sp_mod.SamplingParams = SamplingParams
    lp.LogitsProcessor, lp.MoveDirectionality = LogitsProcessor, MoveDirectionality
    for name, mod in (("vllm", vllm), ("vllm.sampling_params", sp_mod), ("vllm.v1", v1),
                      ("vllm.v1.sample", v1s), ("vllm.v1.sample.logits_processor", lp)):
        monkeypatch.setitem(sys.modules, name, mod)


def run_scenario(monkeypatch, tmp_path, model, extra, completion=FAKE_COMPLETION, pids=(11, 22)):
    """Run bench.apps main() end to end (fake vllm, fake APPS problems); return a JSON-able capture."""
    from bench import generator_vllm as gv
    from bench.apps import runner
    state: dict = {"sps": [], "prompts": [], "chat_calls": []}
    monkeypatch.setattr(gv, "_SAMPLER_LOGIT_FN", dict(gv._SAMPLER_LOGIT_FN))
    monkeypatch.setattr(gv._build_pless_split_logits_processor_class, "_cached", None)
    monkeypatch.setattr(gv, "PlessSplitLogitsProcessor", None, raising=False)
    install_fake_vllm(monkeypatch, state, completion)

    def problems(**kw):
        return iter([types.SimpleNamespace(problem_id=pid, source="CODEFORCES", difficulty="interview",
                                           question=f"Question {pid}?", starter_code="")
                     for pid in pids])

    monkeypatch.setattr(runner, "load_apps", problems)
    think = [] if extra[:1] == ["NO_THINK"] else ["--enable-thinking"]
    extra = [a for a in extra if a != "NO_THINK"]
    argv = (["bench.apps", "--model", model, "--source", "CODEFORCES", "--difficulty", "interview",
             "--temperature", "1.0", "--backend", "vllm", "--results-dir", str(tmp_path),
             "--n-samples", "3"] + think + extra)
    monkeypatch.setattr(sys, "argv", argv)
    runner.main()
    files = sorted((tmp_path / model.replace("/", "--") / "CODEFORCES_interview").glob("*.jsonl"))
    assert len(files) == 1, files
    recs = []
    for line in files[0].read_text().splitlines():
        r = json.loads(line)
        r.pop("timestamp")
        recs.append(r)
    llm_kw = dict(state["llm_kwargs"])
    llm_kw["logits_processors"] = [c.__name__ for c in (llm_kw.get("logits_processors") or [])]
    return {
        "file": files[0].name,
        "chat_calls": state["chat_calls"],
        "prompts": state["prompts"],
        "sampling_params": [{k: sp.kw[k] for k in sorted(sp.kw)} for sp in state["sps"]],
        "llm_kwargs": {k: llm_kw[k] for k in sorted(llm_kw)},
        "records": recs,
    }


def _normalize(obj):
    return json.loads(json.dumps(obj, sort_keys=True))


CASES = [(m, s) for m in MODELS for s in SCENARIOS]


@pytest.mark.parametrize("model,scenario", CASES, ids=[f"{m.split('/')[1]}-{s}" for m, s in CASES])
def test_nonmistral_path_matches_golden(monkeypatch, tmp_path, model, scenario):
    got = _normalize(run_scenario(monkeypatch, tmp_path, model, SCENARIOS[scenario]))
    key = f"{model}::{scenario}"
    if os.environ.get("APPS_GOLDEN_REGEN") == "1":
        data = json.loads(GOLDEN.read_text()) if GOLDEN.exists() else {}
        data[key] = got
        GOLDEN.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
        pytest.skip("golden regenerated")
    golden = json.loads(GOLDEN.read_text())
    assert got == golden[key]


def test_golden_covers_every_case():
    golden = json.loads(GOLDEN.read_text())
    assert set(golden) == {f"{m}::{s}" for m, s in CASES}
