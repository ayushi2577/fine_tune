"""Step 10: read the Excel file with people's scores and say what to do next.

  python scripts/10_read_scores.py --file ratings.xlsx --round baseline
  python scripts/10_read_scores.py --file ratings.xlsx --round run1
"""
import json
from collections import Counter, defaultdict

import numpy as np

from common import start, stop

REAL, SCORES = "Real recording", ["similarity", "naturalness", "pronunciation"]
args, cfg, P = start(__doc__,
                     ("--file", dict(required=True, help="Excel file downloaded from the Google Sheet")),
                     ("--round", dict(required=True)))
rule = cfg["review"]

from openpyxl import load_workbook  # noqa: E402

try:
    book = load_workbook(args.file, read_only=True, data_only=True)
except Exception as e:
    stop(f"Cannot open {args.file}: {e}\nIn Google Sheets use File > Download > Microsoft Excel (.xlsx).")
if "Scores" not in book.sheetnames:
    stop(f"The file has no 'Scores' tab. It has: {book.sheetnames}")
table = list(book["Scores"].iter_rows(values_only=True))
head = [str(h or "").strip().lower() for h in table[0]]
missing = [c for c in ["rater", "round", "model", "language", "sentence id", "clip", *SCORES] if c not in head]
if missing:
    stop(f"The 'Scores' tab has no column {missing}.")
rows = [dict(zip(head, r)) for r in table[1:] if r and r[head.index("rater")]]
rounds = sorted({str(r["round"]) for r in rows})
rows = [r for r in rows if str(r["round"]) == args.round and all(isinstance(r[s], (int, float)) for s in SCORES)]
if not rows:
    stop(f"No scores for round '{args.round}'. The file has: {rounds}")
for r in rows:
    r["rater"] = str(r["rater"]).strip().lower()

# Who counts: people who rated nearly everything and did not give one score to everything.
pack = P.results / "review_packs" / f"review_pack_{args.round}.zip"
total = len({r["clip"] for r in rows})
if pack.exists():
    import zipfile

    total = len(json.loads(zipfile.ZipFile(pack).read("clips.json")))
by_rater = defaultdict(list)
for r in rows:
    by_rater[r["rater"]].append(r)
keep = set()
print(f"\nPEOPLE ({args.round}, {total} clips)")
for name, mine in sorted(by_rater.items()):
    real = [r[s] for r in mine if r["model"] == REAL for s in SCORES]
    note = "ok"
    if len(mine) < rule["min_share_rated"] * total:
        note = "LEFT OUT: not finished"
    elif len({r[s] for r in mine for s in SCORES}) == 1:
        note = "LEFT OUT: same score for everything"
    else:
        keep.add(name)
        if real and np.mean(real) < 3.5:
            note = "CHECK: gave real human recordings a low score"
    print(f"  {name:25} {len(mine):3} clips   {note}")
rows = [r for r in rows if r["rater"] in keep]
if not rows:
    stop("Nobody has finished yet.")
if len(keep) < 3:
    print("  WARNING: fewer than 3 people finished. Ask for more before you decide.")


def mean(model, score, lang=None):
    v = [r[score] for r in rows if r["model"] == model and lang in (None, r["language"])]
    return float(np.mean(v)) if v else None


def overall(model):
    return sum(w * mean(model, s) for s, w in rule["importance"].items())


models = sorted({r["model"] for r in rows if r["model"] != REAL}, key=lambda m: -overall(m))
has_real = any(r["model"] == REAL for r in rows)
print("\nSCORES (1 to 5)")
print(f"  {'':18} {'':9} {'overall':>8} " + " ".join(f"{s:>13}" for s in SCORES))
result = {}
for m in ([REAL] if has_real else []) + models:
    langs = ["all"] + ([] if m == REAL else ["hindi", "hinglish"])
    result[m] = {"overall": round(overall(m), 2)}
    for lang in langs:
        got = {s: mean(m, s, None if lang == "all" else lang) for s in SCORES}
        if None in got.values():
            continue
        result[m][lang] = {s: round(v, 2) for s, v in got.items()}
        print(f"  {m if lang == 'all' else '':18} {lang:9} {result[m]['overall'] if lang == 'all' else '':>8} "
              + " ".join(f"{got[s]:13.2f}" for s in SCORES))
for m in models:
    wrong = Counter(p.strip() for r in rows if r["model"] == m for p in str(r.get("problem") or "").split(",") if p.strip())
    if wrong:
        print(f"  Problems ticked for {m}: " + ", ".join(f"{k} {n}" for k, n in wrong.most_common()))

target = {s: min(rule["target"], mean(REAL, s) - 0.2) if has_real else rule["target"] for s in SCORES}
print("\n  Target: " + ", ".join(f"{s} {v:.2f}" for s, v in target.items()))


def reached(m):
    return all(result[m][lang][s] >= target[s] for lang in ("hindi", "hinglish") if lang in result[m] for s in SCORES)


def change(new, old, score):
    """Average change on the same sentences, and how unsure it is."""
    part = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["model"] in (new, old):
            part[r["sentence id"]][r["model"]].append(r[score])
    d = [np.mean(v[new]) - np.mean(v[old]) for v in part.values() if len(v) == 2]
    return float(np.mean(d)), float(2 * np.std(d, ddof=1) / np.sqrt(len(d))) if len(d) > 1 else 9.0


print("\nDECISION")
if len(models) == 1:
    m = models[0]
    if reached(m):
        decision = f"{m} already reaches the target. Training is not needed."
    else:
        weak = min(((result[m][lang][s] - target[s], s, lang) for lang in ("hindi", "hinglish") if lang in result[m]
                    for s in SCORES))
        decision = f"{m} is set as the score to beat. Weakest point: {weak[1]} in {weak[2]}. Go on with training."
else:
    order = json.loads((P.results / "review_packs" / f"order_{args.round}.json").read_text()) \
        if (P.results / "review_packs" / f"order_{args.round}.json").exists() else None
    if not order:
        stop(f"Cannot tell which model is new. Run 09_review_pack.py --round {args.round} on this machine first.")
    old, new = order
    diff = {s: change(new, old, s) for s in SCORES}
    for s, (d, unsure) in diff.items():
        print(f"  {s:14} {d:+.2f}  (could be off by {unsure:.2f})")
    worse = [s for s, (d, u) in diff.items() if d < -0.1 and -d > u]
    better = [s for s, (d, u) in diff.items() if d >= 0.2 and d > u]
    maybe = [s for s, (d, u) in diff.items() if abs(d) >= 0.2 and abs(d) <= u]
    if reached(new) and not worse:
        decision = f"STOP: {new} reached the target."
    elif worse:
        decision = f"FIX: {new} got worse in {', '.join(worse)}. Change the data or settings and repeat this run."
    elif better:
        decision = f"GO ON: {new} is better in {', '.join(better)}. Do the next run with more data."
    elif maybe:
        decision = f"NOT CLEAR: {', '.join(maybe)} changed, but it may be luck. Ask 3 or more extra people to rate."
    else:
        decision = "STOP: almost no change, so more data is not helping. After run 1, check the data and settings once."
print("  " + decision + "\n")
out = P.results / f"human_scores_{args.round}.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(dict(round=args.round, people=len(keep), target=target, scores=result, decision=decision),
                          ensure_ascii=False, indent=1), encoding="utf-8")
print(f"Saved: {out}")
