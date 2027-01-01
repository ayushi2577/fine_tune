"""Step 1: pick 10 test speakers and lock them. They are never used for training."""
import io
import json

import soundfile as sf

from common import (hub_files, load_audio, need_columns, open_parquet, order_key, pick_text_column,
                    read_group, start, stop)

args, cfg, P = start(__doc__, ("--force", dict(action="store_true", help="pick again (makes old results useless)")))
src, want = cfg["sources"]["indicvoices"], cfg["testset"]
lock, refs = P.testset / "speakers.json", P.testset / "refs"
refs.mkdir(parents=True, exist_ok=True)


def save_voice(fs, s):
    """Download one speaker's voice sample."""
    pf = open_parquet(fs, s["file"])
    cell = read_group(pf, s["group"], ["audio"], s["file"]).column("audio")[s["row"]].as_py()
    x, sr = load_audio(io.BytesIO(cell["bytes"]))
    sf.write(refs / f"{s['speaker']}.wav", x, sr, subtype="PCM_16")


if lock.exists() and not args.force:
    speakers = json.loads(lock.read_text(encoding="utf-8"))
    missing = [s for s in speakers if not (refs / f"{s['speaker']}.wav").exists()]
    if missing:
        fs, _ = hub_files(src["repo"], src["test_files"])
        for s in missing:
            save_voice(fs, s)
    print(f"Test set is already locked: {len(speakers)} speakers, {len(missing)} voice samples downloaded.")
    raise SystemExit

best = {}  # speaker -> cleanest clip
low, high = want["ref_seconds"]
per_gender = {"f": want["speakers"] - want["speakers"] // 2, "m": want["speakers"] // 2}


def enough():
    return all(sum(b["gender"] == g for b in best.values()) >= n for g, n in per_gender.items())


for pattern in (src["test_files"], src["files"]):  # the small test part first, the rest only if needed
    fs, files = hub_files(src["repo"], pattern)
    for path in files:
        if enough() and pattern == src["files"]:
            break
        pf = open_parquet(fs, path)
        text_col = pick_text_column(pf, src["text"], src["repo"])
        cols = [src["speaker"], "gender", "duration", src["snr"], text_col]
        need_columns(pf, cols + ["audio"], src["repo"])
        for g in range(pf.num_row_groups):
            for i, r in enumerate(read_group(pf, g, cols, path).to_pylist()):
                gender, snr = (r["gender"] or " ").lower()[0], r[src["snr"]] or 0
                if gender in per_gender and low <= float(r["duration"] or 0) <= high and snr >= want["min_snr"]:
                    spk = str(r[src["speaker"]])
                    if spk not in best or snr > best[spk]["snr"]:
                        best[spk] = dict(speaker=spk, gender=gender, snr=round(snr, 1), text=r[text_col],
                                         file=path, group=g, row=i)
    if enough():
        break
if not enough():
    stop("Not enough clean speakers. Lower testset.min_snr in config.yaml.")

chosen = []
for g, n in per_gender.items():
    chosen += sorted((b for b in best.values() if b["gender"] == g),
                     key=lambda b: order_key(cfg["seed"], b["speaker"]))[:n]
for s in chosen:
    save_voice(fs, s)
lock.write_text(json.dumps(chosen, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"Locked {len(chosen)} test speakers: {per_gender['f']} female, {per_gender['m']} male.\nSaved: {lock}")
