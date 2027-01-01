"""Step 6: pick the final hours and make the training files.

python scripts/06_build_dataset.py --run run1
"""
import json
from collections import defaultdict

import numpy as np

from common import get_run, order_key, read_csv, read_jsonl, start, stop, test_speaker_ids, write_jsonl

args, cfg, P = start(__doc__, ("--run", dict(default="run1")))
run, rule, seed = get_run(cfg, args.run), cfg["dataset"], cfg["seed"]
clips = {r["id"]: r for r in read_csv(P.clean / "metadata.csv") if r["status"] == "ok"}
if not clips:
    stop("No clean clips. Run 05_clean.py first.")
for r in clips.values():
    r["duration"] = float(r["duration"])

# Keep everything from the earlier run, so each bigger set includes the smaller one.
before = P.manifests / run["include"] if run["include"] else None
old_train = [r["id"] for r in read_jsonl(before / "train.jsonl")] if before else []
old_val = [r["id"] for r in read_jsonl(before / "val.jsonl")] if before else []
if before and not old_train:
    stop(f"{args.run} builds on {run['include']}. Build {run['include']} first.")
lost = [i for i in old_train + old_val if i not in clips]
if lost:
    stop(f"{len(lost)} clips of {run['include']} are no longer clean. Build {run['include']} again first.")
val_speakers = {clips[i]["speaker"] for i in old_val}

chosen = list(old_train)
for source, hours in run["hours"].items():
    cap = (cfg["sources"][source]["minutes_per_speaker"] or 1e9) * 60
    mine = sorted((r for r in clips.values() if r["source"] == source and r["speaker"] not in val_speakers),
                  key=lambda r: order_key(seed, r["id"]))
    taken, per_speaker, texts = set(chosen), defaultdict(float), set()
    total = sum(clips[i]["duration"] for i in old_val if clips[i]["source"] == source)
    for i in chosen:
        if clips[i]["source"] == source:
            total += clips[i]["duration"]
            per_speaker[clips[i]["speaker"]] += clips[i]["duration"]
            texts.add((clips[i]["speaker"], clips[i]["text"]))
    for r in mine:
        if total >= hours * 3600:
            break
        key = (r["speaker"], r["text"])
        if r["id"] in taken or key in texts or per_speaker[r["speaker"]] >= cap:
            continue
        chosen.append(r["id"])
        texts.add(key)
        per_speaker[r["speaker"]] += r["duration"]
        total += r["duration"]
    print(f"{source}: {total / 3600:.2f} of {hours} h")
    if total < hours * 3600 * 0.97:
        print(f"  WARNING: not enough clean clips. Run 04_download.py --run {args.run} --extra 2.2, then 05 and 06 again.")

# Validation: whole speakers that training never hears. Locked in the first run.
val = list(old_val)
if not val:
    by_speaker = defaultdict(list)
    for i in chosen:
        if cfg["sources"][clips[i]["source"]]["speaker"]:  # only sources with real speaker names
            by_speaker[clips[i]["speaker"]].append(i)
    room = rule["val_share"] * sum(clips[i]["duration"] for i in chosen)
    for spk in sorted(by_speaker, key=lambda s: order_key(seed, s)):
        secs = sum(clips[i]["duration"] for i in by_speaker[spk])
        if secs <= room * 1.1:
            val += by_speaker[spk]
            room -= secs
        if room <= 0:
            break
train = [i for i in chosen if i not in set(val)]

# Cloning pairs: a second clip of the same voice, checked by sound.
voices = {i: np.load(P.clean / "voices" / f"{i}.npy") for i in train + val}


def make_rows(ids):
    groups, rows, pairs = defaultdict(list), [], 0
    for i in ids:
        groups[clips[i]["speaker"]].append(i)
    refs = {}
    for i in sorted(ids, key=lambda i: order_key(seed + 1, i)):
        if pairs >= rule["ref_share"] * len(ids):
            break
        named = cfg["sources"][clips[i]["source"]]["speaker"]
        need = rule["same_voice_known" if named else "same_voice_unknown"]
        others = sorted((o for o in groups[clips[i]["speaker"]] if o != i and clips[o]["duration"] <= 15),
                        key=lambda o: order_key(seed, i + o))
        match = next((o for o in others[:200] if float(voices[i] @ voices[o]) >= need), None)
        if match:
            refs[i], pairs = match, pairs + 1
    for i in ids:
        row = dict(id=i, audio=clips[i]["path"], text=clips[i]["text"], duration=clips[i]["duration"])
        if i in refs:
            row.update(ref_audio=clips[refs[i]]["path"], ref_duration=clips[refs[i]]["duration"])
        rows.append(row)
    return rows, pairs


out = P.manifests / args.run
(train_rows, pairs), (val_rows, _) = make_rows(train), make_rows(val)

# Safety checks
named = lambda ids: {clips[i]["speaker"] for i in ids if cfg["sources"][clips[i]["source"]]["speaker"]}  # noqa: E731
blocked = test_speaker_ids(P)
assert not {clips[i]["speaker"] for i in train + val} & blocked, "a test speaker is in the data"
assert not named(train) & named(val), "a speaker is in both training and validation"
assert set(old_train) <= set(train), "data of the earlier run is missing"

write_jsonl(out / "train.jsonl", train_rows)
write_jsonl(out / "val.jsonl", val_rows)
hours = lambda ids: sum(clips[i]["duration"] for i in ids) / 3600  # noqa: E731
mixed = hours([i for i in train if float(clips[i]["english"] or 0) >= 0.1]) / max(1e-9, hours(train))
report = dict(run=args.run, train_clips=len(train), train_hours=round(hours(train), 2), val_clips=len(val),
              val_hours=round(hours(val), 2), voices_with_names=len(named(train)),
              cloning_pairs=f"{pairs / max(1, len(train)):.0%}", hinglish_share=f"{mixed:.0%}")
(out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
print("\n" + "\n".join(f"  {k}: {v}" for k, v in report.items()))
if not val:
    print("  WARNING: no validation clips, so training cannot warn about memorising.")
print(f"\nSaved in {out}\nNext: 07_listen_page.py --run {args.run}")
