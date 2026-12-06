"""Read-only integrity / progress check of the Ministral full1046 batch-0 outputs.

argv: batch_assignment.csv n_samples (config platform path)...
Per (config, platform): lines, distinct task_ids, unparseable, duplicated, trailing newline, wrong
method, wrong sample count, ids unknown to the CSV or of the other platform (problems), records of
other batches (tolerated: the full1046 files are shared by all batches), batch-0 done / missing.
Exit 1 on any problem; with REQUIRE_COMPLETE=1 also when any batch-0 id is missing.
"""
import csv
import json
import os
import sys

csv_path, n_samples = sys.argv[1], int(sys.argv[2])
triples = [sys.argv[i:i + 3] for i in range(3, len(sys.argv), 3)]
plat_of, batch_of = {}, {}
with open(csv_path) as f:
    for r in csv.DictReader(f):
        plat_of[r["task_id"]] = r["platform"]
        batch_of[r["task_id"]] = r["batch"].strip()
problems = incomplete = 0
for cfg, plat, path in triples:
    want = {t for t, p in plat_of.items() if p == plat and batch_of[t] == "0"}
    if not os.path.exists(path):
        print(f"{cfg}/{plat}: MISSING {path} batch0_done=0/{len(want)}")
        incomplete += 1
        continue
    data = open(path, "rb").read()
    trailing = "n/a" if not data else ("yes" if data.endswith(b"\n") else "no")
    ids, bad, wrong_method, bad_samples = [], 0, 0, 0
    for raw in data.split(b"\n"):
        if not raw.strip():
            continue
        try:
            r = json.loads(raw)
            ids.append(str(r["task_id"]))
        except Exception:
            bad += 1
            continue
        wrong_method += r.get("method") != cfg
        bad_samples += len(r.get("samples") or []) != n_samples
    seen, dups = set(), set()
    for t in ids:
        (dups if t in seen else seen).add(t)
    unknown = sorted(t for t in seen if t not in plat_of)
    wrong_plat = sorted(t for t in seen if t in plat_of and plat_of[t] != plat)
    other = sorted(t for t in seen if t in plat_of and plat_of[t] == plat and batch_of[t] != "0")
    done = want & seen
    missing = len(want) - len(done)
    print(f"{cfg}/{plat}: lines={len(ids) + bad} distinct={len(seen)} unparseable={bad} duplicated={len(dups)} "
          f"trailing_newline={trailing} wrong_method={wrong_method} bad_samples={bad_samples} "
          f"unknown_ids={len(unknown)} wrong_platform={len(wrong_plat)} other_batches={len(other)} "
          f"batch0_done={len(done)}/{len(want)} missing={missing}  ({path})")
    if dups:
        print(f"  duplicated (<=10): {sorted(dups)[:10]}")
    if unknown or wrong_plat:
        print(f"  unknown/wrong-platform (<=10): {(unknown + wrong_plat)[:10]}")
    if bad or dups or trailing == "no" or wrong_method or bad_samples or unknown or wrong_plat:
        problems += 1
    if missing:
        incomplete += 1
req = os.environ.get("REQUIRE_COMPLETE", "0") == "1"
status = "PROBLEMS" if problems else ("INCOMPLETE" if (incomplete and req) else "OK")
print(f"INTEGRITY {status}: files_with_problems={problems} incomplete_files={incomplete} require_complete={int(req)}")
sys.exit(1 if problems or (req and incomplete) else 0)
