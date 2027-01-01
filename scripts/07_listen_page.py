"""Step 7: a page with the most doubtful training clips, for a 5 minute check.

python scripts/07_listen_page.py --run run1
"""
from common import read_csv, read_jsonl, start, stop
from pages import write_page

args, cfg, P = start(__doc__, ("--run", dict(default="run1")))
ids = {r["id"] for r in read_jsonl(P.manifests / args.run / "train.jsonl")}
if not ids:
    stop("No training file. Run 06_build_dataset.py first.")
rows = sorted((r for r in read_csv(P.clean / "metadata.csv") if r["id"] in ids),
              key=lambda r: -float(r["doubt"]))[: cfg["listen"]["doubtful_clips"]]
page = P.manifests / args.run / "listen_check.html"
write_page(page, "Is this clip good?",
           "These are the clips the computer doubts most. Mark bad if a word is wrong or missing, "
           "more than one person speaks, there is noise or music, or the start or end is cut.",
           "check", [dict(id=r["id"], text=r["text"], lang=r["source"], audio=[["Clip", r["path"]]]) for r in rows])
print(f"Open in your browser: {page}\n3 or fewer bad clips: go to 08_train.py. "
      "More: lower the max_mismatch limits in config.yaml, then run 05_clean.py --redo and 06 again.")
