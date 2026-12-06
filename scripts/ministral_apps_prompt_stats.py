"""Offline: token lengths of the Ministral APPS prompts (bench.apps Mistral reasoning path) for CF-748.

Builds ``format_prompt_apps_ministral`` (Ministral system prompt, direct token ids) for every task id in
``--ids-file`` using a locally cached tokenizer, and prints max / p99 / p50 prompt length and whether
``max_model_len >= max_new_tokens + max_prompt`` holds. Every prompt also passes through
``check_ministral_prompt_ids`` (inside ``format_prompt_apps_ministral``), so a tokenizer that renders
'[THINK]'/'[/THINK]' as plain text aborts the script.

The tokenizer is loaded with ``HF_HUB_OFFLINE=1`` (set below unless already set). If the 8B tokenizer is
not cached, pass the cached 3B (same Ministral-3 family) as a PROXY via ``--tokenizer`` and report it as such.

Example::

    uv run python scripts/ministral_apps_prompt_stats.py \\
        --tokenizer mistralai/Ministral-3-8B-Reasoning-2512 --max-model-len 34900 --max-new-tokens 32768
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def percentile(values: list[int], q: float) -> int:
    """Nearest-rank percentile (q in (0, 100])."""
    s = sorted(values)
    rank = max(1, math.ceil(q / 100.0 * len(s)))
    return s[rank - 1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", default="mistralai/Ministral-3-8B-Reasoning-2512")
    ap.add_argument("--ids-file", type=Path, default=REPO / "data" / "cf_interview_748_ids.txt")
    ap.add_argument("--source", default="CODEFORCES")
    ap.add_argument("--difficulty", default="interview")
    ap.add_argument("--max-new-tokens", type=int, default=32768)
    ap.add_argument("--max-model-len", type=int, default=34900)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    import transformers
    from bench.apps.dataset import load_apps
    from bench.apps.ministral import load_prompt_tokenizer
    from bench.apps.prompts import format_prompt_apps_ministral

    tok = load_prompt_tokenizer(args.tokenizer)  # same loader as the runner (fix_mistral_regex=True)
    wanted = {int(t) for t in args.ids_file.read_text().split()}
    problems = [p for p in load_apps(source=args.source, difficulty=args.difficulty) if p.problem_id in wanted]
    missing = wanted - {p.problem_id for p in problems}

    lengths = {}
    for p in problems:
        ids, _ = format_prompt_apps_ministral(p, tok)
        lengths[p.problem_id] = len(ids)
    vals = list(lengths.values())
    worst = max(lengths, key=lengths.get)
    need = args.max_new_tokens + max(vals)
    out = {
        "tokenizer": args.tokenizer, "tokenizer_class": type(tok).__name__,
        "transformers": transformers.__version__, "ids_file": str(args.ids_file),
        "n_ids": len(wanted), "n_prompts": len(vals), "n_missing": len(missing),
        "max": max(vals), "p99": percentile(vals, 99), "p50": percentile(vals, 50), "min": min(vals),
        "argmax_task_id": worst, "max_new_tokens": args.max_new_tokens, "max_model_len": args.max_model_len,
        "needed_len": need, "fits": args.max_model_len >= need,
        "headroom_tokens": args.max_model_len - need,
    }
    print(json.dumps(out, indent=1))
    if args.out_json:
        args.out_json.write_text(json.dumps({**out, "lengths": lengths}, indent=1) + "\n")


if __name__ == "__main__":
    main()
