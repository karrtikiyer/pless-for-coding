"""Stub-based tests for scripts/gpu2_launch_cf748_effk_nofloor.sh.

Builds a throwaway git repo mimicking the GPU2 checkout (with the REAL runner / run script / split +
merge helpers copied in), a fake vLLM venv whose `python` answers the version probe from env vars and
otherwise records `-m bench.apps` invocations (it never imports vllm/torch), and a fake nvidia-smi.
No GPU, no network, no ssh, no real vLLM launch. Every pgrep pattern is scoped to this test's tmp dir
(PGREP_SCOPE).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts/gpu2_launch_cf748_effk_nofloor.sh"
BRANCH = "feat/pless-variants-mps"
COPY = ["bench/apps/runner.py", "run_cf748_apps_qwen3.sh", "bench/generator_vllm.py",
        "bench/pless_variants_vllm.py", "scripts/cf748_split_ids.py", "scripts/cf748_merge_validate.py", "scripts/gpu2_launch_cf748_effk_nofloor.sh",
        "data/cf_interview_748_ids.txt"]
OUT_SUB = "Qwen--Qwen3-8B/CODEFORCES_interview"
JSONL = "pless_effk_nofloor_think_t1.0_t1.0.jsonl"

PY_STUB = r"""#!/usr/bin/env bash
# Fake vLLM-venv python. Version probe -> env-controlled answers; `-c` (run script's `import vllm`
# probe) -> ok; `-m bench.apps ...` -> record env + args, append one fake record per task id; any other
# invocation (stdlib helper scripts) -> the real interpreter.
if [[ "$1" == "-I" && "$2" == "-c" && "$3" == *importlib.metadata* ]]; then
  echo "vllm=${STUB_VLLM-0.32.0}"; echo "torch=${STUB_TORCH-2.13.0+cu130}"
  echo "flashinfer-python=${STUB_FI-0.7.0.post1}"; exit 0
fi
if [[ "$1" == "-c" ]]; then exit 0; fi
if [[ "$1" == "-m" && "$2" == "bench.apps" ]]; then
  echo "STUBRUN CVD=${CUDA_VISIBLE_DEVICES-unset} V2=${VLLM_USE_V2_MODEL_RUNNER-unset} FI=${VLLM_USE_FLASHINFER_SAMPLER-unset} MP=${VLLM_WORKER_MULTIPROC_METHOD-unset} PATH=$PATH"
  echo "STUBARGS $*"
  ids=""; res=""; model=""; method=""; topp=""; rk=""; prev=""
  for a in "$@"; do [[ "$prev" == "--task-ids-file" ]] && ids="$a"; [[ "$prev" == "--results-dir" ]] && res="$a"; [[ "$prev" == "--model" ]] && model="$a"
    [[ "$prev" == "--method" ]] && method="$a"; [[ "$prev" == "--top-p" ]] && topp="$a"; [[ "$prev" == "--renyi-k" ]] && rk="$a"; prev="$a"; done
  # Output name = bench.apps.runner._method_key/_output_path for the three CF-748 launcher arms.
  case "$method" in
    temp)        fname="temp_p${topp}_think_t1.0_t1.0.jsonl"; extra=", \"top_p\": $topp, \"top_k\": 0" ;;
    pless_renyi) fname="pless_renyi_think_t1.0_k${rk}_t1.0.jsonl"; extra=", \"renyi_k\": $rk" ;;
    pless_effk)  fname="pless_effk_think_t1.0_t1.0.jsonl"; extra="" ;;
    pless_min2)  fname="pless_min2_think_t1.0_t1.0.jsonl"; extra="" ;;
    *)           method="pless_effk_nofloor"; fname="pless_effk_nofloor_think_t1.0_t1.0.jsonl"; extra="" ;;
  esac
  sleep "${STUB_SLEEP:-0}"
  if [[ -n "${STUB_RC:-}" ]]; then echo "STUB TRACEBACK boom"; exit "$STUB_RC"; fi
  d="$res/${model//\//--}/CODEFORCES_interview"; mkdir -p "$d"
  for t in $(cat "$ids"); do
    echo "Completed problem_id=$t"
    printf '{"model": "%s", "backend": "vllm", "method": "%s", "temperature": 1.0, "task_id": %s, "source": "CODEFORCES", "difficulty": "interview", "samples": ["a","b","c","d","e","f","g","h","i","j"]%s}\n' "$model" "$method" "$t" "$extra" >> "$d/$fname"
  done
  exit 0
fi
exec __REAL_PY__ "$@"
""".replace("__REAL_PY__", sys.executable)


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture
def env(tmp_path: Path):
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin/python").write_text(PY_STUB)
    (venv / "bin/ninja").write_text("#!/usr/bin/env bash\nexit 0\n")
    stubs = tmp_path / "stubs"; stubs.mkdir()
    (stubs / "nvidia-smi").write_text(
        '#!/usr/bin/env bash\necho "0, ${STUB_MEM0:-5}"\n[[ -n "${STUB_ONE_GPU:-}" ]] || echo "1, ${STUB_MEM1:-7}"\n')
    for f in list(stubs.iterdir()) + list((venv / "bin").iterdir()):
        f.chmod(0o755)
    repo = tmp_path / "repo"; repo.mkdir()
    subprocess.run(["git", "init", "-q", "-b", BRANCH, str(repo)], check=True)
    _git(repo, "config", "user.email", "t@t"); _git(repo, "config", "user.name", "t")
    for rel in COPY:
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, repo / rel)
    (repo / ".gitignore").write_text("logs/\nresults/\ndata/cf748_split/\n")
    _git(repo, "add", "."); _git(repo, "commit", "-qm", "init")
    r = subprocess.run([sys.executable, "-I", str(repo / "scripts/cf748_split_ids.py"), "split",
                        "--input", str(repo / "data/cf_interview_748_ids.txt"),
                        "--out-dir", str(repo / "data/cf748_split")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    e = {k: v for k, v in os.environ.items()
         if k not in ("DRY_RUN", "SMOKE", "SMOKE_IDS", "SEED", "ARMS", "GPUS", "CUDA_VISIBLE_DEVICES",
                      "VLLM_USE_FLASHINFER_SAMPLER", "VLLM_USE_V2_MODEL_RUNNER", "VLLM_WORKER_MULTIPROC_METHOD",
                      "EXPECT_HEAD", "MAX_MODEL_LEN", "GPU_MEM_UTIL", "MODEL", "RESULTS_ROOT",
                      "SMOKE_RESULTS_ROOT", "ARM")}
    e.update(REPO=str(repo), BRANCH=BRANCH, VLLM_VENV=str(venv), NVIDIA_SMI_BIN=str(stubs / "nvidia-smi"),
             EXPECT_RUNNER_SHA256=_sha(repo / "bench/apps/runner.py"), GPU2_LAUNCHER_DETACHED="1",
             PGREP_SCOPE=str(tmp_path), LAUNCH_PATH=f"{venv}/bin:/usr/bin:/bin", STAGGER_SECONDS="0",
             LAUNCH_CHECK_SECONDS="1", HF_HOME=str(tmp_path / "hf"), TIMEOUT_BIN="", SETSID_BIN="")
    yield {"repo": repo, "env": e, "tmp": tmp_path, "venv": venv}
    subprocess.run(["pkill", "-f", f"{repo}/logs/cf748_effk_launch_"], check=False)
    subprocess.run(["pkill", "-f", f"{tmp_path}/FAKE_MARKER"], check=False)


def _run(e: dict, **extra: str) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(SCRIPT)], env={**e, **extra}, capture_output=True, text=True, timeout=120)


def _qlog(repo: Path) -> str:
    p = repo / "logs/gpu2_launch_cf748_effk.log"
    return p.read_text() if p.exists() else ""


def _fake_proc(env, args: str, secs: int = 30) -> None:
    subprocess.run(["bash", "-c", f"(exec -a '{env['tmp']}/FAKE_MARKER {args}' sleep {secs}) >/dev/null 2>&1 &"],
                   check=True)
    time.sleep(0.3)


def _assert_nothing_launched(env) -> None:
    assert not list(env["repo"].glob("logs/cf748_effk_launch_*"))
    assert not (env["repo"] / "results").exists()


def _stop(env, needle: str, **extra) -> str:
    r = _run(env["env"], **extra)
    log = _qlog(env["repo"])
    assert r.returncode != 0, log + r.stdout + r.stderr
    assert "STOP:" in log and needle in log, log
    assert "nothing launched" in log
    _assert_nothing_launched(env)
    return log


# ---------------------------------------------------------------- dry run
def test_dry_run_full_prints_everything_launches_nothing(env):
    r = _run(env["env"], DRY_RUN="1")
    log = _qlog(env["repo"])
    assert r.returncode == 0, log + r.stderr
    _assert_nothing_launched(env)
    assert "versions: vllm=0.32.0 torch=2.13.0+cu130 flashinfer-python=0.7.0.post1 (match expected)" in log
    assert "split verify OK" in log and "374" in log
    assert "both GPUs free" in log and "ninja:" in log
    assert f"pin: sha256 bench/apps/runner.py = {_sha(env['repo'] / 'bench/apps/runner.py')}" in log
    repo = env["repo"]
    for g, half in ((0, "even"), (1, "odd")):
        line = next(l for l in log.splitlines() if f"DRY: GPU{g} would run:" in l)
        for want in ("VLLM_USE_V2_MODEL_RUNNER=0", "VLLM_USE_FLASHINFER_SAMPLER=1", "SKIP_EVAL=1", "SEED=42",
                     "ARMS=pless_effk_nofloor", f"GPUS={g}", "GPU_MEM_UTIL=0.96", f"VLLM_VENV={env['venv']}",
                     f"TASK_IDS_FILE={repo}/data/cf748_split/cf748_{half}_ids.txt",
                     f"RESULTS_DIR={repo}/results/_cf748_effk_nofloor_split/gpu{g}",
                     "MODEL=Qwen/Qwen3-8B", "N_SAMPLES=10", "MAX_TOKENS=32768", "run_cf748_apps_qwen3.sh"):
            assert want in line, (want, line)
        assert "MULTI_ARM" not in line.split("run_cf748")[0].replace("-u MULTI_ARM", "")
    assert "DRY: would write" in log and "manifest.json" in log and "resume_gpu0.sh" in log
    assert "DRY RUN complete" in log


def test_dry_run_smoke_default_two_ids(env):
    r = _run(env["env"], DRY_RUN="1", SMOKE="1")
    log = _qlog(env["repo"])
    assert r.returncode == 0, log + r.stderr
    _assert_nothing_launched(env)
    ids = sorted(int(x) for x in (env["repo"] / "data/cf_interview_748_ids.txt").read_text().split())
    assert f"SMOKE ids: {ids[0]} {ids[1]}" in log
    lines = [l for l in log.splitlines() if "would run:" in l]
    assert len(lines) == 1 and "GPU0 would run:" in lines[0]
    assert "results/_cf748_effk_nofloor_smoke/" in lines[0] and "SEED=42" in lines[0]
    assert "_cf748_effk_nofloor_split" not in lines[0]


def test_dry_run_smoke_override_ids_and_gpu(env):
    r = _run(env["env"], DRY_RUN="1", SMOKE="1", SMOKE_IDS="6 8 9", SMOKE_GPU="1")
    log = _qlog(env["repo"])
    assert r.returncode == 0, log
    assert "SMOKE ids: 6 8 9" in log and "DRY: GPU1 would run:" in log and "GPUS=1" in log


def test_smoke_id_not_in_list_stops(env):
    _stop(env, "not in", DRY_RUN="1", SMOKE="1", SMOKE_IDS="1 3")  # 3 is not in the 748 list


# ---------------------------------------------------------------- gates
def test_gate_venv_missing(env):
    _stop(env, "VLLM_VENV", DRY_RUN="1", VLLM_VENV=str(env["tmp"] / "nope"))


@pytest.mark.parametrize("var,val,needle", [
    ("STUB_VLLM", "0.21.0", "vllm=0.21.0"),
    ("STUB_TORCH", "2.11.0+cu130", "torch=2.11.0+cu130"),
    ("STUB_FI", "MISSING", "flashinfer-python=MISSING"),
])
def test_gate_versions(env, var, val, needle):
    _stop(env, needle, DRY_RUN="1", **{var: val})


def test_gate_dirty_tree(env):
    (env["repo"] / "run_cf748_apps_qwen3.sh").write_text("#!/bin/bash\n")
    _stop(env, "dirty", DRY_RUN="1")


def test_gate_wrong_branch(env):
    _stop(env, "branch", DRY_RUN="1", BRANCH="main")


def test_gate_expect_head(env):
    head = _git(env["repo"], "rev-parse", "HEAD")
    r = _run(env["env"], DRY_RUN="1", EXPECT_HEAD=head)
    assert r.returncode == 0, _qlog(env["repo"])
    _stop(env, "HEAD", DRY_RUN="1", EXPECT_HEAD="0" * 40)


def test_gate_runner_pin_required_and_checked(env):
    _stop(env, "EXPECT_RUNNER_SHA256 is REQUIRED", DRY_RUN="1", EXPECT_RUNNER_SHA256="")
    _stop(env, "sha256 mismatch", DRY_RUN="1", EXPECT_RUNNER_SHA256="a" * 64)


def test_gate_runner_lacks_variant(env):
    p = env["repo"] / "bench/apps/runner.py"
    p.write_text(p.read_text().replace("pless_effk_nofloor", "pless_effk_xx"))
    _git(env["repo"], "commit", "-qam", "old runner")
    _stop(env, "runner lacks", DRY_RUN="1", EXPECT_RUNNER_SHA256=_sha(p))


def test_gate_script_lacks_arm(env):
    p = env["repo"] / "run_cf748_apps_qwen3.sh"
    p.write_text(p.read_text().replace("pless_effk_nofloor)", "pless_effk_xx)"))
    _git(env["repo"], "commit", "-qam", "old script")
    _stop(env, "lacks the pless_effk_nofloor arm", DRY_RUN="1")


def test_gate_split_file_missing(env):
    (env["repo"] / "data/cf748_split/cf748_odd_ids.txt").unlink()
    _stop(env, "cf748_odd_ids.txt", DRY_RUN="1")


def test_gate_split_overlap(env):
    d = env["repo"] / "data/cf748_split"
    odd = d / "cf748_odd_ids.txt"
    odd.write_text(odd.read_text() + (d / "cf748_even_ids.txt").read_text().split()[0] + "\n")
    _stop(env, "overlap", DRY_RUN="1")


def test_gate_split_union(env):
    odd = env["repo"] / "data/cf748_split/cf748_odd_ids.txt"
    odd.write_text("\n".join(odd.read_text().split()[:-1]) + "\n")
    _stop(env, "union", DRY_RUN="1")


def test_gate_gpu0_busy(env):
    _stop(env, "GPU0 busy", DRY_RUN="1", STUB_MEM0="9000")


def test_gate_gpu1_busy(env):
    _stop(env, "GPU1 busy", DRY_RUN="1", STUB_MEM1="9000")


def test_gate_gpu1_missing(env):
    _stop(env, "did not report both", DRY_RUN="1", STUB_ONE_GPU="1")


@pytest.mark.parametrize("cmd", ["python -m bench.apps --model x", "bash run_cf748_apps_qwen3.sh",
                                 "python scripts/run_pless_variants_ministral_3b_lcb_cuda.py"])
def test_gate_runner_already_running(env, cmd):
    _fake_proc(env, cmd)
    _stop(env, "already running", DRY_RUN="1")


def test_gate_ninja_missing(env):
    (env["venv"] / "bin/ninja").unlink()
    _stop(env, "ninja", DRY_RUN="1")


def test_gate_spawn_refused(env):
    _stop(env, "spawn", DRY_RUN="1", VLLM_WORKER_MULTIPROC_METHOD="spawn")


def test_gate_bad_gpu_mem_util(env):
    _stop(env, "GPU_MEM_UTIL", DRY_RUN="1", GPU_MEM_UTIL="1.5")


# ---------------------------------------------------------------- stub launch (fake python; no vLLM)
def _wait(path: Path, needle: str, secs: float = 30) -> str:
    t0 = time.time()
    while time.time() - t0 < secs:
        if path.exists() and needle in path.read_text():
            return path.read_text()
        time.sleep(0.3)
    raise AssertionError(f"{needle!r} not in {path}:\n{path.read_text() if path.exists() else 'MISSING'}")


def test_stub_launch_full(env):
    repo = env["repo"]
    r = _run(env["env"])
    log = _qlog(repo)
    assert r.returncode == 0, log + r.stderr
    ldirs = list(repo.glob("logs/cf748_effk_launch_*"))
    assert len(ldirs) == 1
    L = ldirs[0]
    man = json.loads((L / "manifest.json").read_text())
    assert man["seed"] == 42 and man["arm"] == "pless_effk_nofloor" and man["smoke"] is False
    assert man["versions"] == {"vllm": "0.32.0", "torch": "2.13.0+cu130", "flashinfer-python": "0.7.0.post1"}
    assert man["git_head"] == _git(repo, "rev-parse", "HEAD")
    assert man["sha256"]["bench/apps/runner.py"] == _sha(repo / "bench/apps/runner.py")
    assert man["split"]["even"]["sha256"] == _sha(repo / "data/cf748_split/cf748_even_ids.txt")
    assert man["split"]["odd"]["count"] == 374 and man["split"]["input"]["count"] == 748
    assert "IST" in man["start_time_ist"]
    assert man["env"]["VLLM_USE_V2_MODEL_RUNNER"] == "0" and man["env"]["GPU_MEM_UTIL"] == "0.96"
    # env snapshots: effective runner env per GPU + the launcher's own env
    assert isinstance(man["launcher_env_snapshot"], list)
    assert f"HF_HOME={env['tmp'] / 'hf'}" in man["launcher_env_snapshot"]
    snap = man["gpus"]["0"]["env_snapshot"]
    for want in ("VLLM_USE_V2_MODEL_RUNNER=0", "VLLM_USE_FLASHINFER_SAMPLER=1", "PYTHONUNBUFFERED=1"):
        assert want in snap, snap
    assert not any(x.startswith("CUDA_VISIBLE_DEVICES=") or x.startswith("VLLM_WORKER_MULTIPROC_METHOD=")
                   for x in snap)
    for g, half in ((0, "even"), (1, "odd")):
        res = repo / f"results/_cf748_effk_nofloor_split/gpu{g}"
        glog = _wait(res / OUT_SUB / f"cf748_gpu{g}.log", "STUBARGS")
        assert f"CVD={g} V2=0 FI=1 MP=unset" in glog
        assert f"--task-ids-file {repo}/data/cf748_split/cf748_{half}_ids.txt" in glog
        assert "--method pless_effk_nofloor --temperature 1.0 --seed 42" in glog
        assert "--gpu-memory-utilization 0.96" in glog and "--n-samples 10 --max-new-tokens 32768" in glog
        assert man["gpus"][str(g)]["results_dir"] == str(res)
        # the python output log is the run script's per-GPU log inside RESULTS_DIR
        rlog = res / OUT_SUB / f"cf748_gpu{g}.log"
        assert man["gpus"][str(g)]["runner_log"] == str(rlog)
        assert f"tail -f {rlog}" in log
        assert str(rlog) in (L / f"gpu{g}" / f"resume_gpu{g}.sh").read_text()
        assert str(rlog) in (L / "integrity_check.sh").read_text()
        for f in (f"run_gpu{g}.sh", f"resume_gpu{g}.sh"):
            assert (L / f"gpu{g}" / f).exists()
            subprocess.run(["bash", "-n", str(L / f"gpu{g}" / f)], check=True)
    # wait for both wrappers to finish, then the integrity check validates the union
    for g in (0, 1):
        _wait(repo / f"logs/cf748_effk_nofloor_gpu{g}.log", "WRAPPER DONE rc=0")
    ic = subprocess.run(["bash", str(L / "integrity_check.sh")], capture_output=True, text=True, timeout=60)
    assert ic.returncode == 0, ic.stdout + ic.stderr
    assert "CHECK OK" in ic.stdout and "a=374 b=374 union=748" in ic.stdout
    assert "GPU0 records=374 completed_line=yes" in ic.stdout
    assert "GPU1 records=374 completed_line=yes" in ic.stdout
    # second launch refuses: results exist is only logged, but the launch dir lock / gates still run
    assert "existing results" in log


def test_resume_refuses_while_running(env):
    repo = env["repo"]
    r = _run(env["env"], STUB_SLEEP="20")
    assert r.returncode == 0, _qlog(repo)
    L = next(repo.glob("logs/cf748_effk_launch_*"))
    rr = subprocess.run(["bash", str(L / "gpu0/resume_gpu0.sh")], capture_output=True, text=True, timeout=30,
                        env={**env["env"]})
    assert rr.returncode == 1 and "already running" in rr.stderr
    # and a second launcher refuses because a runner is running
    r2 = _run(env["env"], DRY_RUN="1")
    assert r2.returncode != 0 and "already running" in _qlog(repo)


def test_resume_relaunches_after_exit(env):
    repo = env["repo"]
    r = _run(env["env"], SMOKE="1")
    assert r.returncode == 0, _qlog(repo)
    L = next(repo.glob("logs/cf748_effk_launch_*"))
    glog = repo / "logs/cf748_effk_nofloor_gpu0_smoke.log"
    _wait(glog, "WRAPPER DONE rc=0")
    rr = subprocess.run(["bash", str(L / "gpu0/resume_gpu0.sh")], capture_output=True, text=True, timeout=30,
                        env={**env["env"]})
    assert rr.returncode == 0, rr.stdout + rr.stderr
    assert "relaunched" in rr.stdout
    t0 = time.time()
    while glog.read_text().count("WRAPPER DONE rc=0") < 2 and time.time() - t0 < 30:
        time.sleep(0.3)
    assert glog.read_text().count("WRAPPER DONE rc=0") == 2


def test_stub_launch_smoke(env):
    repo = env["repo"]
    r = _run(env["env"], SMOKE="1", SMOKE_IDS="6 8")
    log = _qlog(repo)
    assert r.returncode == 0, log + r.stderr
    L = next(repo.glob("logs/cf748_effk_launch_*_smoke"))
    man = json.loads((L / "manifest.json").read_text())
    assert man["smoke"] is True and man["smoke_ids"] == [6, 8] and list(man["gpus"]) == ["0"]
    res = Path(man["gpus"]["0"]["results_dir"])
    assert "_cf748_effk_nofloor_smoke" in str(res)
    _wait(repo / "logs/cf748_effk_nofloor_gpu0_smoke.log", "WRAPPER DONE rc=0")
    recs = [json.loads(l) for l in (res / OUT_SUB / JSONL).read_text().splitlines()]
    assert [x["task_id"] for x in recs] == [6, 8]
    ic = subprocess.run(["bash", str(L / "integrity_check.sh")], capture_output=True, text=True, timeout=60)
    assert ic.returncode == 0 and "SMOKE CHECK OK" in ic.stdout, ic.stdout + ic.stderr
    assert "GPU0 records=2 completed_line=yes" in ic.stdout
    assert not (repo / "results/_cf748_effk_nofloor_split").exists()


def test_runner_failure_is_visible(env):
    """Non-zero runner rc -> run script rc 4 -> wrapper logs FAILED, launcher exits 1 and tails the PYTHON log."""
    repo = env["repo"]
    r = _run(env["env"], STUB_RC="1", LAUNCH_CHECK_SECONDS="4")
    log = _qlog(repo)
    assert r.returncode == 1, log
    for g in (0, 1):
        wl = _wait(repo / f"logs/cf748_effk_nofloor_gpu{g}.log", "WRAPPER FAILED rc=")
        assert "WRAPPER FAILED rc=4" in wl and "WRAPPER DONE rc=0" not in wl
        assert f"FAIL: GPU{g}" in log
        rlog = repo / f"results/_cf748_effk_nofloor_split/gpu{g}" / OUT_SUB / f"cf748_gpu{g}.log"
        assert f"runner log tail ({rlog})" in log
    assert "STUB TRACEBACK boom" in log
    L = next(repo.glob("logs/cf748_effk_launch_*"))
    ic = subprocess.run(["bash", str(L / "integrity_check.sh")], capture_output=True, text=True, timeout=60)
    assert ic.returncode != 0
    assert "GPU0 records=0 completed_line=no" in ic.stdout and "GPU1 records=0 completed_line=no" in ic.stdout


# ---------------------------------------------------------------- secrets never written
SECRETS = {"HF_TOKEN": "hf_SECRET123", "HF_HUB_TOKEN": "hf_SECRET456", "MY_API_KEY": "k_SECRET789",
           "PYTHON_PASSWORD": "p_SECRET000", "CUDA_auth_cred": "c_SECRET111"}


def _grep_tree(root: Path, needles) -> list[str]:
    hits = []
    for p in root.rglob("*"):
        if p.is_file():
            data = p.read_bytes()
            hits += [f"{p}: {n}" for n in needles if n.encode() in data]
    return hits


@pytest.mark.parametrize("mode", [{}, {"DRY_RUN": "1"}, {"SMOKE": "1"}])
def test_secret_env_values_never_written(env, mode):
    repo = env["repo"]
    r = _run(env["env"], **SECRETS, **mode)
    assert r.returncode == 0, _qlog(repo) + r.stderr
    if "DRY_RUN" not in mode:
        wl = "logs/cf748_effk_nofloor_gpu0" + ("_smoke" if "SMOKE" in mode else "") + ".log"
        _wait(repo / wl, "WRAPPER DONE rc=0")
        L = next(repo.glob("logs/cf748_effk_launch_*"))
        man = json.loads((L / "manifest.json").read_text())
        names = [x.split("=", 1)[0] for x in man["launcher_env_snapshot"]]
        names += [x.split("=", 1)[0] for g in man["gpus"].values() for x in g["env_snapshot"]]
        assert not [n for n in names if any(k in n.upper() for k in ("TOKEN", "KEY", "SECRET", "PASS", "CRED", "AUTH"))]
        assert any(n == "HF_HOME" for n in names)          # non-secret HF_ vars still recorded
    vals = list(SECRETS.values())
    hits = _grep_tree(repo / "logs", vals) + _grep_tree(repo / "results", vals) if (repo / "results").exists() \
        else _grep_tree(repo / "logs", vals)
    assert hits == [], hits
    assert not any(v in r.stdout + r.stderr for v in vals)


# ---------------------------------------------------------------- Qwen-default golden (A76 is live)
# The Qwen defaults (paths, lock, logs, commands, manifest, generated scripts) must stay byte-identical
# to the launcher at d40302a. Golden captured from that UNMODIFIED launcher with CF748_EFFK_WRITE_GOLDEN=1.
GOLDEN = Path(__file__).resolve().parent / "data/gpu2_launch_cf748_effk_qwen_golden.json"
DS_MODEL = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
DS_DIR = "deepseek-ai--DeepSeek-R1-Distill-Llama-8B"
DS_SLUG = "deepseek-r1-distill-llama-8b"


def _norm(text: str, tmp: Path) -> str:
    import re
    text = text.replace(str(tmp), "<TMP>").replace(sys.executable, "<PY>")
    text = re.sub(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} IST", "<IST>", text)
    text = re.sub(r"\d{8}_\d{6}", "<TS>", text)
    text = re.sub(r"\b[0-9a-f]{64}\b", "<SHA>", text)
    text = re.sub(r"\b[0-9a-f]{40}\b", "<HEAD>", text)
    text = re.sub(r"(pid[ =]|PID[ =]|PID=)\d+", r"\1<PID>", text)
    text = re.sub(r"lock=(flock|pidfile)", "lock=<LOCK>", text)   # flock on Linux, pidfile on macOS
    return text


def _manifest_view(man: dict, tmp: Path) -> dict:
    m = json.loads(json.dumps(man))
    m.pop("launcher_env_snapshot"); m.pop("hostname")
    for g in m["gpus"].values():
        g.pop("env_snapshot")
    return json.loads(_norm(json.dumps(m, sort_keys=True), tmp))


def _tree(root: Path, tmp: Path) -> list[str]:
    return sorted(_norm(str(p.relative_to(tmp)), tmp) for p in root.rglob("*") if p.is_file()) if root.exists() else []


def _capture(env, **extra) -> dict:
    """Dry run (full + smoke) logs, then a full stub launch: manifest + generated scripts + file tree."""
    repo, tmp, out = env["repo"], env["tmp"], {}
    qlog = repo / "logs/gpu2_launch_cf748_effk.log"
    for name, mode in (("dry_full", {}), ("dry_smoke", {"SMOKE": "1", "SMOKE_IDS": "6 8"})):
        r = _run(env["env"], DRY_RUN="1", **mode, **extra)
        assert r.returncode == 0, _qlog(repo) + r.stderr
        out[name] = _norm(qlog.read_text(), tmp).splitlines()
        qlog.unlink()
    r = _run(env["env"], **extra)
    assert r.returncode == 0, _qlog(repo) + r.stderr
    for g in (0, 1):
        _wait(repo / f"logs/cf748_effk_nofloor_gpu{g}.log", "WRAPPER DONE rc=0")
    L = next(repo.glob("logs/cf748_effk_launch_*"))
    out["manifest"] = _manifest_view(json.loads((L / "manifest.json").read_text()), tmp)
    for f in ("integrity_check.sh", "gpu0/run_gpu0.sh", "gpu0/resume_gpu0.sh", "gpu1/run_gpu1.sh",
              "gpu1/resume_gpu1.sh"):
        out[f] = _norm((L / f).read_text(), tmp).splitlines()
    out["tree_logs"] = _tree(repo / "logs", tmp)
    out["tree_results"] = _tree(repo / "results", tmp)
    return out


@pytest.mark.parametrize("extra", [{}, {"MODEL": "Qwen/Qwen3-8B"}], ids=["unset", "explicit"])
def test_qwen_default_matches_golden(env, extra):
    got = _capture(env, **extra)
    if os.environ.get("CF748_EFFK_WRITE_GOLDEN") == "1" and not extra:
        GOLDEN.write_text(json.dumps(got, indent=1, sort_keys=True) + "\n")
        pytest.skip(f"wrote {GOLDEN}")
    want = json.loads(GOLDEN.read_text())
    assert sorted(got) == sorted(want)
    for k in want:
        assert got[k] == want[k], k


# ---------------------------------------------------------------- non-default MODEL (DeepSeek)
def _ds_qlog(repo: Path) -> Path:
    return repo / f"logs/gpu2_launch_cf748_effk_{DS_SLUG}.log"


def test_deepseek_requires_max_model_len(env):
    repo = env["repo"]
    r = _run(env["env"], DRY_RUN="1", MODEL=DS_MODEL)
    log = _ds_qlog(repo).read_text() if _ds_qlog(repo).exists() else ""
    assert r.returncode != 0, log + r.stdout + r.stderr
    assert "STOP:" in log and "MAX_MODEL_LEN" in log and "nothing launched" in log, log
    assert not (repo / "logs/gpu2_launch_cf748_effk.log").exists()      # Qwen launcher log untouched
    _assert_nothing_launched(env)


def test_deepseek_dry_run_tagged_paths(env):
    repo = env["repo"]
    pidfile_mode = not (env["env"].get("FLOCK_BIN") or shutil.which("flock"))
    qlock = repo / "logs/gpu2_launch_cf748_effk.lock"
    if pidfile_mode:   # a LIVE holder of the Qwen lock must not block a DeepSeek launch (separate lock)
        (repo / "logs").mkdir(exist_ok=True)
        qlock.write_text(f"{os.getpid()}\n")
    r = _run(env["env"], DRY_RUN="1", MODEL=DS_MODEL, MAX_MODEL_LEN="40960")
    log = _ds_qlog(repo).read_text()
    assert r.returncode == 0, log + r.stderr
    _assert_nothing_launched(env)
    assert not (repo / "logs/gpu2_launch_cf748_effk.log").exists()
    if pidfile_mode:
        assert qlock.read_text() == f"{os.getpid()}\n"            # Qwen lock untouched
        rq = _run(env["env"], DRY_RUN="1")                         # ...and it still blocks a Qwen launch
        assert rq.returncode != 0 and "holds" in _qlog(repo), _qlog(repo)
        qlock.unlink(); (repo / "logs/gpu2_launch_cf748_effk.log").unlink()
    for g in (0, 1):
        line = next(l for l in log.splitlines() if f"DRY: GPU{g} would run:" in l)
        for want in (f"MODEL={DS_MODEL}", "MAX_MODEL_LEN=40960", "MAX_TOKENS=32768", "SEED=42",
                     f"RESULTS_DIR={repo}/results/_cf748_effk_nofloor_split_{DS_SLUG}/gpu{g}",
                     "run_cf748_apps_qwen3.sh"):
            assert want in line, (want, line)
        pl = next(l for l in log.splitlines() if f"DRY: GPU{g} python output" in l)
        assert f"/gpu{g}/{DS_DIR}/CODEFORCES_interview/cf748_gpu{g}.log" in pl, pl
        assert f"logs/cf748_effk_nofloor_{DS_SLUG}_gpu{g}.log" in pl, pl
    assert "Qwen" not in log, [l for l in log.splitlines() if "Qwen" in l]
    # smoke dry run: tagged smoke root
    r = _run(env["env"], DRY_RUN="1", SMOKE="1", MODEL=DS_MODEL, MAX_MODEL_LEN="40960")
    assert r.returncode == 0
    line = next(l for l in _ds_qlog(repo).read_text().splitlines() if "would run:" in l and "SMOKE" not in l
                and "_smoke" in l)
    assert f"results/_cf748_effk_nofloor_smoke_{DS_SLUG}/" in line, line
    assert f"cf748_effk_nofloor_{DS_SLUG}_gpu0_smoke.log" in _ds_qlog(repo).read_text()


def test_deepseek_stub_launch_manifest_and_merge_check(env):
    repo = env["repo"]
    r = _run(env["env"], MODEL=DS_MODEL, MAX_MODEL_LEN="40960")
    log = _ds_qlog(repo).read_text()
    assert r.returncode == 0, log + r.stderr
    for g in (0, 1):
        wl = repo / f"logs/cf748_effk_nofloor_{DS_SLUG}_gpu{g}.log"
        _wait(wl, "WRAPPER DONE rc=0")
        assert not (repo / f"logs/cf748_effk_nofloor_gpu{g}.log").exists()   # Qwen wrapper logs untouched
    assert not (repo / "results/_cf748_effk_nofloor_split").exists()          # Qwen results root untouched
    L = next(repo.glob("logs/cf748_effk_launch_*"))
    man = json.loads((L / "manifest.json").read_text())
    assert man["model"] == DS_MODEL
    assert man["env"]["MAX_MODEL_LEN"] == "40960" and man["env"]["MAX_TOKENS"] == "32768"
    for g in (0, 1):
        res = repo / f"results/_cf748_effk_nofloor_split_{DS_SLUG}/gpu{g}"
        assert man["gpus"][str(g)]["results_dir"] == str(res)
        assert man["gpus"][str(g)]["runner_log"] == str(res / DS_DIR / f"CODEFORCES_interview/cf748_gpu{g}.log")
        glog = (res / DS_DIR / f"CODEFORCES_interview/cf748_gpu{g}.log").read_text()
        assert f"--model {DS_MODEL} " in glog and "--max-model-len 40960" in glog
        assert "--max-new-tokens 32768" in glog and "--seed 42" in glog
    # integrity check runs cf748_merge_validate.py with --model DS (records carry the DS model name)
    ic = subprocess.run(["bash", str(L / "integrity_check.sh")], capture_output=True, text=True, timeout=60)
    assert ic.returncode == 0, ic.stdout + ic.stderr
    assert "CHECK OK" in ic.stdout and "a=374 b=374 union=748" in ic.stdout
    assert f"--model {DS_MODEL}" in (L / "integrity_check.sh").read_text()



# ---------------------------------------------------------------- MODEL validation (no shell injection)
def test_model_injection_rejected_nothing_executed(env):
    repo, tmp = env["repo"], env["tmp"]
    bad = f"x/y$(touch {tmp}/PWNED)"
    for mode in ({}, {"DRY_RUN": "1"}, {"SMOKE": "1"}):
        r = _run(env["env"], MODEL=bad, MAX_MODEL_LEN="40960", **mode)
        assert r.returncode != 0, r.stdout + r.stderr
        time.sleep(1)
        assert not (tmp / "PWNED").exists() and not (repo / "PWNED").exists()
        assert not list(repo.glob("logs/cf748_effk_launch_*"))
        assert not (repo / "results").exists()
    logs = "".join(p.read_text() for p in repo.glob("logs/*.log"))
    assert "STOP:" in logs and "MODEL" in logs and "nothing launched" in logs, logs


@pytest.mark.parametrize("bad", ["   ", "foo/", "a/b/c", " Qwen/Qwen3-8B", "Qwen/Qwen3-8B ", "/x", "a b/c"])
def test_model_bad_shape_rejected(env, bad):
    repo = env["repo"]
    r = _run(env["env"], DRY_RUN="1", MODEL=bad, MAX_MODEL_LEN="40960")
    logs = "".join(p.read_text() for p in repo.glob("logs/*.log"))
    assert r.returncode != 0, logs + r.stdout
    assert "STOP:" in logs and "MODEL must match" in logs, logs
    _assert_nothing_launched(env)


@pytest.mark.parametrize("ok", ["qwen/qwen3-8b", DS_MODEL])
def test_model_good_shape_accepted(env, ok):
    r = _run(env["env"], DRY_RUN="1", MODEL=ok, MAX_MODEL_LEN="40960")
    assert r.returncode == 0, "".join(p.read_text() for p in env["repo"].glob("logs/*.log")) + r.stderr


def test_deepseek_launch_dir_tagged(env):
    repo = env["repo"]
    r = _run(env["env"], SMOKE="1", MODEL=DS_MODEL, MAX_MODEL_LEN="40960")
    assert r.returncode == 0, _ds_qlog(repo).read_text() + r.stderr
    L = next(repo.glob("logs/cf748_effk_launch_*"))
    assert L.name.endswith(f"_{DS_SLUG}_smoke"), L.name
    _wait(repo / f"logs/cf748_effk_nofloor_{DS_SLUG}_gpu0_smoke.log", "WRAPPER DONE rc=0")
    ic = subprocess.run(["bash", str(L / "integrity_check.sh")], capture_output=True, text=True, timeout=60)
    assert ic.returncode == 0 and "SMOKE CHECK OK" in ic.stdout, ic.stdout + ic.stderr


# ---------------------------------------------------------------- cross-model busy detection
QWEN_PROCS = ["python -m bench.apps --model Qwen/Qwen3-8B --results-dir R",
              "bash logs/cf748_effk_launch_20261117_120000/gpu0/run_gpu0.sh"]
DS_PROCS = [f"python -m bench.apps --model {DS_MODEL} --results-dir R",
            f"bash logs/cf748_effk_launch_20261117_120000_{DS_SLUG}/gpu1/run_gpu1.sh"]


@pytest.mark.parametrize("cmd", QWEN_PROCS)
def test_running_qwen_job_blocks_deepseek_launch(env, cmd):
    _fake_proc(env, cmd)
    r = _run(env["env"], DRY_RUN="1", MODEL=DS_MODEL, MAX_MODEL_LEN="40960")
    log = _ds_qlog(env["repo"]).read_text()
    assert r.returncode != 0 and "already running" in log, log
    _assert_nothing_launched(env)


@pytest.mark.parametrize("cmd", DS_PROCS)
def test_running_deepseek_job_blocks_qwen_launch(env, cmd):
    _fake_proc(env, cmd)
    _stop(env, "already running", DRY_RUN="1")


# ---------------------------------------------------------------- ARM override (topp0.9 / renyi_k0.35)
# The default arm (pless_effk_nofloor) stays byte-identical (golden above). Each extra arm gets an
# "_<arm>" tag after the model tag on every default path / log / lock / launch dir, and its own
# --method / output filename (bench.apps.runner._method_key + _output_path) in the integrity/merge commands.
NEW_ARMS = {
    "topp0.9": ("temp", "temp_p0.9_think_t1.0_t1.0.jsonl", "--method temp --top-p 0.9 --top-k 0 --temperature 1.0"),
    "renyi_k0.35": ("pless_renyi", "pless_renyi_think_t1.0_k0.35_t1.0.jsonl",
                    "--method pless_renyi --renyi-k 0.35 --temperature 1.0"),
    # vLLM-only variant WITH the min-2 floor (floor-vs-no-floor comparison against the default arm).
    "pless_effk": ("pless_effk", "pless_effk_think_t1.0_t1.0.jsonl", "--method pless_effk --temperature 1.0"),
    # vLLM-only variant: plain p-less threshold (sum p^2) WITH the min-2 floor.
    "pless_min2": ("pless_min2", "pless_min2_think_t1.0_t1.0.jsonl", "--method pless_min2 --temperature 1.0"),
}
BUILTIN_ARMS = ("topp0.9", "renyi_k0.35")   # built-in methods: no register() needed
VARIANT_ARMS = ("pless_effk", "pless_min2")  # vLLM-only variants: register() gate applies
MODELS = {"qwen": ({}, "", "Qwen--Qwen3-8B"),
          "deepseek": ({"MODEL": DS_MODEL, "MAX_MODEL_LEN": "40960"}, f"_{DS_SLUG}", DS_DIR)}


def _arm_qlog(repo: Path, mtag: str, arm: str) -> Path:
    return repo / f"logs/gpu2_launch_cf748_effk{mtag}_{arm}.log"


def _no_default_arm_artifacts(repo: Path, mtag: str) -> None:
    """Nothing an effk launch (same model) would write was touched by an extra-arm launch."""
    assert not (repo / f"logs/gpu2_launch_cf748_effk{mtag}.log").exists()
    assert not (repo / f"results/_cf748_effk_nofloor_split{mtag}").exists()
    assert not (repo / f"results/_cf748_effk_nofloor_smoke{mtag}").exists()
    for g in (0, 1):
        assert not (repo / f"logs/cf748_effk_nofloor{mtag}_gpu{g}.log").exists()


@pytest.mark.parametrize("model", list(MODELS))
@pytest.mark.parametrize("arm", list(NEW_ARMS))
def test_new_arm_dry_run_tagged_paths(env, arm, model):
    repo = env["repo"]
    extra, mtag, mdir = MODELS[model]
    method, out_file, _ = NEW_ARMS[arm]
    r = _run(env["env"], DRY_RUN="1", ARM=arm, **extra)
    ql = _arm_qlog(repo, mtag, arm)
    log = ql.read_text() if ql.exists() else ""
    assert r.returncode == 0, log + r.stdout + r.stderr + "".join(p.read_text() for p in repo.glob("logs/*.log"))
    _assert_nothing_launched(env)
    _no_default_arm_artifacts(repo, mtag)
    assert f"arm={arm} seed=42" in log
    assert f"arm={arm} -> method={method} output_file={out_file}" in log
    for g in (0, 1):
        res = f"{repo}/results/_cf748_effk_nofloor_split{mtag}_{arm}/gpu{g}"
        line = next(l for l in log.splitlines() if f"DRY: GPU{g} would run:" in l)
        for want in (f"ARMS={arm}", "SEED=42", f"RESULTS_DIR={res}", "MAX_TOKENS=32768", "N_SAMPLES=10",
                     "GPU_MEM_UTIL=0.96", f"GPUS={g}", "run_cf748_apps_qwen3.sh"):
            assert want in line, (want, line)
        assert "ARMS=pless_effk_nofloor" not in line
        wl = next(l for l in log.splitlines() if f"DRY: GPU{g} would write" in l)
        assert f"/logs/cf748_effk_launch_" in wl and f"{mtag}_{arm}/gpu{g}/run_gpu{g}.sh" in wl, wl
        pl = next(l for l in log.splitlines() if f"DRY: GPU{g} python output" in l)
        assert f"{res}/{mdir}/CODEFORCES_interview/cf748_gpu{g}.log" in pl, pl
        assert f"logs/cf748_effk_nofloor{mtag}_{arm}_gpu{g}.log" in pl, pl
        assert f"existing results: GPU{g} none ({res}/{mdir}/CODEFORCES_interview/{out_file} absent)" in log
    # smoke dry run: arm-tagged smoke root, smoke wrapper log
    r = _run(env["env"], DRY_RUN="1", SMOKE="1", SMOKE_IDS="6 8", ARM=arm, **extra)
    assert r.returncode == 0, ql.read_text()
    slog = ql.read_text()
    line = [l for l in slog.splitlines() if "DRY: GPU0 would run:" in l][-1]
    assert f"results/_cf748_effk_nofloor_smoke{mtag}_{arm}/" in line and f"ARMS={arm}" in line, line
    assert f"logs/cf748_effk_nofloor{mtag}_{arm}_gpu0_smoke.log" in slog
    assert f"{mtag}_{arm}_smoke/gpu0/run_gpu0.sh" in slog
    _no_default_arm_artifacts(repo, mtag)


@pytest.mark.parametrize("model", list(MODELS))
@pytest.mark.parametrize("arm", list(NEW_ARMS))
def test_new_arm_stub_launch_integrity_and_merge(env, arm, model):
    repo, tmp = env["repo"], env["tmp"]
    extra, mtag, mdir = MODELS[model]
    method, out_file, args = NEW_ARMS[arm]
    r = _run(env["env"], ARM=arm, **extra)
    log = _arm_qlog(repo, mtag, arm).read_text()
    assert r.returncode == 0, log + r.stderr
    for g in (0, 1):
        _wait(repo / f"logs/cf748_effk_nofloor{mtag}_{arm}_gpu{g}.log", "WRAPPER DONE rc=0")
    _no_default_arm_artifacts(repo, mtag)
    ldirs = list(repo.glob("logs/cf748_effk_launch_*"))
    assert len(ldirs) == 1 and ldirs[0].name.endswith(f"{mtag}_{arm}"), ldirs
    L = ldirs[0]
    man = json.loads((L / "manifest.json").read_text())
    assert man["arm"] == arm and man["method"] == method and man["output_file"] == out_file
    assert man["seed"] == 42 and man["env"]["SEED"] == "42" and man["env"]["ARMS"] == arm
    for g in (0, 1):
        res = repo / f"results/_cf748_effk_nofloor_split{mtag}_{arm}/gpu{g}"
        assert man["gpus"][str(g)]["results_dir"] == str(res)
        assert man["gpus"][str(g)]["runner_log"] == str(res / mdir / f"CODEFORCES_interview/cf748_gpu{g}.log")
        glog = (res / mdir / f"CODEFORCES_interview/cf748_gpu{g}.log").read_text()
        assert f"{args} --seed 42" in glog, glog
        assert (res / mdir / "CODEFORCES_interview" / out_file).is_file()
        assert str(res) in (L / f"gpu{g}/resume_gpu{g}.sh").read_text()
    ic_text = (L / "integrity_check.sh").read_text()
    assert f"--method {method} --temperature 1.0 --n-samples 10" in ic_text
    assert f"--filename {out_file}" in ic_text and "pless_effk_nofloor" not in ic_text
    ic = subprocess.run(["bash", str(L / "integrity_check.sh")], capture_output=True, text=True, timeout=60)
    assert ic.returncode == 0, ic.stdout + ic.stderr
    assert "CHECK OK" in ic.stdout and "a=374 b=374 union=748" in ic.stdout
    assert "GPU0 records=374 completed_line=yes" in ic.stdout and "GPU1 records=374 completed_line=yes" in ic.stdout
    # the printed merge command works as printed (out dir filled in)
    merge = next(l for l in ic.stdout.splitlines() if "scripts/cf748_merge_validate.py" in l and "--out-results-dir" in l)
    merged = tmp / "merged"
    m = subprocess.run(["bash", "-c", "cd " + str(repo) + " && " + merge.strip().replace("<merged results dir>", str(merged))],
                       capture_output=True, text=True, timeout=60)
    assert m.returncode == 0 and "MERGE OK" in m.stdout, m.stdout + m.stderr
    recs = [json.loads(l) for l in (merged / mdir / "CODEFORCES_interview" / out_file).read_text().splitlines()]
    assert len(recs) == 748 and {x["method"] for x in recs} == {method}


@pytest.mark.parametrize("arm", list(NEW_ARMS))
def test_new_arm_stub_smoke(env, arm):
    repo = env["repo"]
    method, out_file, args = NEW_ARMS[arm]
    r = _run(env["env"], SMOKE="1", SMOKE_IDS="6 8", ARM=arm)
    assert r.returncode == 0, _arm_qlog(repo, "", arm).read_text() + r.stderr
    L = next(repo.glob("logs/cf748_effk_launch_*"))
    assert L.name.endswith(f"_{arm}_smoke"), L.name
    _wait(repo / f"logs/cf748_effk_nofloor_{arm}_gpu0_smoke.log", "WRAPPER DONE rc=0")
    man = json.loads((L / "manifest.json").read_text())
    res = Path(man["gpus"]["0"]["results_dir"])
    assert f"_cf748_effk_nofloor_smoke_{arm}" in str(res)
    assert (res / OUT_SUB / out_file).is_file()
    ic = subprocess.run(["bash", str(L / "integrity_check.sh")], capture_output=True, text=True, timeout=60)
    assert ic.returncode == 0 and "SMOKE CHECK OK" in ic.stdout, ic.stdout + ic.stderr
    assert f"method={method}" in ic.stdout and "GPU0 records=2 completed_line=yes" in ic.stdout
    _no_default_arm_artifacts(repo, "")


def test_new_arm_does_not_need_effk_in_runner(env):
    """The pless_effk_nofloor/register() gate is effk-only: topp0.9 / renyi_k0.35 still launch from a runner
    without it (they only need their own method string), while the effk arm STOPs."""
    p = env["repo"] / "bench/apps/runner.py"
    p.write_text(p.read_text().replace("pless_effk_nofloor", "pless_effk_xx"))
    _git(env["repo"], "commit", "-qam", "old runner")
    for arm in BUILTIN_ARMS:
        r = _run(env["env"], DRY_RUN="1", ARM=arm, EXPECT_RUNNER_SHA256=_sha(p))
        assert r.returncode == 0, _arm_qlog(env["repo"], "", arm).read_text()
    _stop(env, "runner lacks", DRY_RUN="1", EXPECT_RUNNER_SHA256=_sha(p))


@pytest.mark.parametrize("arm,old,new", [
    ("topp0.9", '"temp"', '"tmp"'),
    ("renyi_k0.35", '"pless_renyi"', '"pless_renyi_x"'),
    ("pless_effk", '"pless_effk"', '"pless_effk_x"'),
    ("pless_min2", '"pless_min2"', '"pless_min2_x"'),
])
def test_new_arm_gate_runner_lacks_method(env, arm, old, new):
    p = env["repo"] / "bench/apps/runner.py"
    p.write_text(p.read_text().replace(old, new))
    _git(env["repo"], "commit", "-qam", "old runner")
    r = _run(env["env"], DRY_RUN="1", ARM=arm, EXPECT_RUNNER_SHA256=_sha(p))
    log = _arm_qlog(env["repo"], "", arm).read_text()
    assert r.returncode != 0 and "STOP:" in log and "runner lacks" in log and "nothing launched" in log, log
    _assert_nothing_launched(env)


@pytest.mark.parametrize("arm,old,new", [
    ("topp0.9", "topp*)", "toppx*)"),
    ("topp0.9", "--top-k 0 --temperature 1.0", "--top-k 20 --temperature 1.0"),
    ("renyi_k0.35", "renyi_k*)", "renyik*)"),
    ("renyi_k0.35", "--renyi-k ${1#renyi_k} --temperature 1.0", "--renyi-k ${1#renyi_k} --temperature 0.6"),
    ("pless_effk", 'pless_effk) echo', 'pless_effkx) echo'),
    ("pless_effk", "--method pless_effk --temperature 1.0", "--method pless_effk --temperature 0.6"),
    ("pless_min2", 'pless_min2) echo', 'pless_min2x) echo'),
    ("pless_min2", "--method pless_min2 --temperature 1.0", "--method pless_min2 --temperature 0.6"),
])
def test_new_arm_gate_run_script_arm_args(env, arm, old, new):
    p = env["repo"] / "run_cf748_apps_qwen3.sh"
    assert old in p.read_text()
    p.write_text(p.read_text().replace(old, new))
    _git(env["repo"], "commit", "-qam", "changed run script")
    r = _run(env["env"], DRY_RUN="1", ARM=arm)
    log = _arm_qlog(env["repo"], "", arm).read_text()
    assert r.returncode != 0 and "STOP:" in log and f"lacks the {arm} arm" in log, log
    _assert_nothing_launched(env)


@pytest.mark.parametrize("bad", ["TOPP0.9", "topp 0.9", "", " topp0.9", "topp0.9 ", "topp0.95", "renyi_k0.4",
                                 "pless", "temp", "pless_effk_nofloor;x", "../x"])
def test_arm_not_in_allow_list_rejected(env, bad):
    repo = env["repo"]
    r = _run(env["env"], DRY_RUN="1", ARM=bad)
    logs = "".join(p.read_text() for p in repo.glob("logs/*.log"))
    assert r.returncode != 0, logs + r.stdout
    assert "STOP:" in logs and "ARM must be one of" in logs and "nothing launched" in logs, logs
    assert not (repo / "logs/gpu2_launch_cf748_effk.log").exists()
    _assert_nothing_launched(env)


def test_arm_injection_rejected_nothing_executed(env):
    repo, tmp = env["repo"], env["tmp"]
    bad = f"x$(touch {tmp}/PWNED)"
    for mode in ({}, {"DRY_RUN": "1"}, {"SMOKE": "1"}, {"MODEL": DS_MODEL, "MAX_MODEL_LEN": "40960"}):
        r = _run(env["env"], ARM=bad, **mode)
        assert r.returncode != 0, r.stdout + r.stderr
        time.sleep(1)
        assert not (tmp / "PWNED").exists() and not (repo / "PWNED").exists()
        assert not list(repo.glob("logs/cf748_effk_launch_*"))
        assert not (repo / "results").exists()
    logs = "".join(p.read_text() for p in repo.glob("logs/*.log"))
    assert "STOP:" in logs and "ARM must be one of" in logs, logs
    assert not (repo / "logs/gpu2_launch_cf748_effk.log").exists()


def test_explicit_default_arm_is_default(env):
    """ARM=pless_effk_nofloor == ARM unset: untagged log/lock/paths."""
    r = _run(env["env"], DRY_RUN="1", ARM="pless_effk_nofloor")
    log = _qlog(env["repo"])
    assert r.returncode == 0, log
    assert "results/_cf748_effk_nofloor_split/gpu0" in log and "-> method=" not in log
    assert list((env["repo"] / "logs").glob("gpu2_launch_cf748_effk*.log")) == [env["repo"] / "logs/gpu2_launch_cf748_effk.log"]


# cross-arm busy detection: the busy patterns are model/arm-neutral
EFFK_PROCS = ["python -m bench.apps --model Qwen/Qwen3-8B --method pless_effk_nofloor --results-dir R",
              "bash logs/cf748_effk_launch_20261117_120000/gpu0/run_gpu0.sh",
              f"bash logs/cf748_effk_launch_20261117_120000_{DS_SLUG}/gpu1/run_gpu1.sh"]
TOPP_PROCS = ["python -m bench.apps --model Qwen/Qwen3-8B --method temp --top-p 0.9 --results-dir R",
              "bash logs/cf748_effk_launch_20261121_120000_topp0.9/gpu0/run_gpu0.sh",
              f"bash logs/cf748_effk_launch_20261121_120000_{DS_SLUG}_renyi_k0.35/gpu1/run_gpu1.sh"]


@pytest.mark.parametrize("cmd", EFFK_PROCS)
@pytest.mark.parametrize("arm", list(NEW_ARMS))
def test_running_effk_job_blocks_new_arm_launch(env, cmd, arm):
    _fake_proc(env, cmd)
    r = _run(env["env"], DRY_RUN="1", ARM=arm)
    log = _arm_qlog(env["repo"], "", arm).read_text()
    assert r.returncode != 0 and "already running" in log, log
    _assert_nothing_launched(env)


@pytest.mark.parametrize("cmd", TOPP_PROCS)
def test_running_new_arm_job_blocks_effk_launch(env, cmd):
    _fake_proc(env, cmd)
    _stop(env, "already running", DRY_RUN="1")
    r = _run(env["env"], DRY_RUN="1", MODEL=DS_MODEL, MAX_MODEL_LEN="40960")
    assert r.returncode != 0 and "already running" in _ds_qlog(env["repo"]).read_text()


# ---------------------------------------------------------------- pless_effk arm: the register() gate applies to it too
@pytest.mark.parametrize("arm", VARIANT_ARMS)
def test_effk_floor_arm_gate_runner_lacks_register(env, arm):
    """pless_effk / pless_min2 are vLLM-only variants: like the default effk arm they need register()."""
    p = env["repo"] / "bench/apps/runner.py"
    p.write_text(p.read_text().replace("register()", "regstr()"))
    _git(env["repo"], "commit", "-qam", "runner without register()")
    r = _run(env["env"], DRY_RUN="1", ARM=arm, EXPECT_RUNNER_SHA256=_sha(p))
    log = _arm_qlog(env["repo"], "", arm).read_text()
    assert r.returncode != 0 and "STOP:" in log and "register()" in log and "nothing launched" in log, log
    _assert_nothing_launched(env)
    for arm in BUILTIN_ARMS:   # built-in arms are unaffected by a missing register()
        r = _run(env["env"], DRY_RUN="1", ARM=arm, EXPECT_RUNNER_SHA256=_sha(p))
        assert r.returncode == 0, _arm_qlog(env["repo"], "", arm).read_text()


@pytest.mark.parametrize("arm", VARIANT_ARMS)
def test_effk_floor_arm_gate_spawn_refused(env, arm):
    r = _run(env["env"], DRY_RUN="1", ARM=arm, VLLM_WORKER_MULTIPROC_METHOD="spawn")
    log = _arm_qlog(env["repo"], "", arm).read_text()
    assert r.returncode != 0 and "STOP:" in log and "spawn" in log, log
    _assert_nothing_launched(env)


@pytest.mark.parametrize("arm", VARIANT_ARMS)
def test_effk_floor_arm_logs_register_gate(env, arm):
    r = _run(env["env"], DRY_RUN="1", ARM=arm)
    log = _arm_qlog(env["repo"], "", arm).read_text()
    assert r.returncode == 0, log
    assert f"runner has method {arm} + register()" in log, log


@pytest.mark.parametrize("bad", ["pless_topmass", "pless_gini_nofloor", "pless_min2x", "pless_min"])
def test_rejection_message_lists_effk_floor_arm(env, bad):
    r = _run(env["env"], DRY_RUN="1", ARM=bad)
    logs = "".join(p.read_text() for p in env["repo"].glob("logs/*.log"))
    assert r.returncode != 0
    assert ("ARM must be one of: pless_effk_nofloor (default) topp0.9 renyi_k0.35 pless_effk pless_min2 "
            f"(got '{bad}')") in logs, logs
    _assert_nothing_launched(env)
