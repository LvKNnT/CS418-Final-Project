"""Slot-level error analysis of the final models' test predictions.

Reads qa_<task>_1.csv (columns y, pred) written by runs/run_case_study.sh for SAFM (101) and ACM (102),
aligns each row with the test MR in data/l2kd_data, and reports, per task:
  - missing-value rate: share of MR values that appear verbatim in a reference but not in the prediction
  - exact-match rate with any reference
The repo writes CSV rows in batch order, not test-file order, so rows are matched to MRs by their
references (rows none of whose references identify a single MR are skipped).
It also writes runs/logs/case_examples.txt with examples where the two systems differ.

Run with the project's conda env from the project root:
  .conda-safm/python.exe -I runs/analyze_predictions.py
"""
import ast, csv, glob, json, re, sys, random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TASKS = ["e2enlg", "rnnlg.rest", "rnnlg.hotel", "rnnlg.laptop"]
RUNS = {"SAFM": "101", "ACM": "102"}
csv.field_size_limit(10**7)


def norm(s):
    return " ".join(re.sub(r"[^a-z0-9£$ ]", " ", s.lower()).split())


def mr_values(task, mr):
    if task == "e2enlg":   # name[The Waterman], eatType[pub], ...
        return [v for _, v in re.findall(r"(\w+)\[(.*?)\]", mr)]
    vals = []              # inform(name='x';food=basque;...)
    for part in re.sub(r"^\w+\(|\)$", "", mr).split(";"):
        if "=" in part:
            vals.append(part.split("=", 1)[1].strip("'\" "))
    return vals


def load_test(task):
    d = json.load(open(ROOT / f"data/l2kd_data/{task}_to_squad-test-v2.0.json", encoding="utf-8"))["data"]
    rows = []
    for a in d:
        for p in a["paragraphs"]:
            for q in p["qas"]:
                rows.append((p["context"], [x["text"] for x in q["answers"]]))
    return rows


def load_preds(run_id, task):
    f = glob.glob(glob.escape(str(ROOT)) + f"/runs/models/gpt2/lll/{run_id}_*/rnnlg.laptop/qa_{task}_1.csv")
    if not f:
        return None
    with open(f[0], encoding="utf-8") as fh:
        r = [row for row in csv.reader(fh) if row][1:]   # the repo writes CSVs with blank lines on Windows
    return [row[1].strip() for row in r], [row[0] for row in r]


def main():
    out = []
    summary = {}
    random.seed(0)
    for task in TASKS:
        test = load_test(task)
        by_ref = {}
        for mr, refs in test:
            for r in refs:
                by_ref.setdefault(r, set()).add(mr)
        aligned, ys_of = {}, {}
        for name, rid in RUNS.items():
            p = load_preds(rid, task)
            if p is None:
                print(f"missing predictions for {name} {task}", file=sys.stderr)
                continue
            pr, ys = p
            assert len(pr) == len(test), (name, task, len(pr), len(test))
            # CSV rows are in batch order, and the loader re-pairs some references, so recover each
            # row's MR from any one of its references that belongs to a single MR.
            rows = []
            for y, p_ in zip(ys, pr):
                refs = ast.literal_eval(y)
                mr = next((next(iter(by_ref[r])) for r in refs if len(by_ref.get(r, ())) == 1), None)
                rows.append((mr, refs, p_ if mr is not None else None))
            aligned[name], ys_of[name] = rows, ys
        for name, rows in aligned.items():
            checked = missing = exact = n = 0
            for mr, refs, p in rows:
                if p is None:
                    continue
                n += 1
                np_ = norm(p)
                for v in mr_values(task, mr):
                    nv = norm(v)
                    if nv and any(nv in norm(r) for r in refs):
                        checked += 1
                        missing += nv not in np_
                exact += any(np_ == norm(r) for r in refs)
            summary[(name, task)] = (100 * missing / max(checked, 1), 100 * exact / max(n, 1), checked, n)
        if len(aligned) == 2:
            assert ys_of["SAFM"] == ys_of["ACM"], "the two runs wrote rows in different orders"
            diff = []
            for (mr, refs, a), (_, _, b) in zip(aligned["SAFM"], aligned["ACM"]):
                if a is not None and b is not None and norm(a) != norm(b):
                    vals = [norm(v) for v in mr_values(task, mr) if norm(v) and any(norm(v) in norm(r) for r in refs)]
                    ma = [v for v in vals if v not in norm(a)]
                    mb = [v for v in vals if v not in norm(b)]
                    diff.append((len(ma) != len(mb), mr, refs[0], a, b, ma, mb))
            n_diff = len(diff)
            out.append(f"===== {task}: {n_diff}/{len(test)} outputs differ between SAFM and ACM")
            pick = [d for d in diff if d[0]][:6] + random.sample(diff, min(3, len(diff)))
            for _, mr, ref, a, b, ma, mb in pick:
                out.append(f"MR  : {mr}\nREF : {ref}\nSAFM: {a}   [missing: {ma}]\nACM : {b}   [missing: {mb}]\n")
    print(f"{'task':14s} {'method':5s} {'missing%':>9s} {'exact%':>7s} {'#values':>8s} {'#aligned':>8s}")
    for (name, task), (m, e, c, n) in sorted(summary.items(), key=lambda x: (TASKS.index(x[0][1]), x[0][0])):
        print(f"{task:14s} {name:5s} {m:9.2f} {e:7.2f} {c:8d} {n:8d}")
    (ROOT / "runs/logs/case_examples.txt").write_text("\n".join(out), encoding="utf-8")
    print("examples -> runs/logs/case_examples.txt")


if __name__ == "__main__":
    main()
