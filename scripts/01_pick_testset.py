"""Step 1: pick 10 test speakers and lock them. They are never used for training.

Each speaker gets a voice sample, and a second real recording when there is one.
"""
import io
import json

import soundfile as sf

from common import (hub_files, load_audio, need_columns, open_parquet, order_key, pick_text_column,
                    prepare_text, read_group, start, stop)

args, cfg, P = start(__doc__, ("--force", dict(action="store_true", help="pick again (makes old results useless)")))
src, want = cfg["sources"]["indicvoices"], cfg["testset"]
lock, refs = P.testset / "speakers.json", P.testset / "refs"
refs.mkdir(parents=True, exist_ok=True)


def voice_files(s):
    """The voice sample is clip 0. Clip 1 is another real recording of the same person."""
    return [(refs / f"{s['speaker']}{tail}.wav", c) for tail, c in zip(("", "_real"), s["clips"])]


def save_voices(fs, speakers):
    for s in speakers:
        for out, c in voice_files(s):
            if out.exists() and not args.force:
                continue
            pf = open_parquet(fs, c["file"])
            cell = read_group(pf, c["group"], ["audio"], c["file"]).column("audio")[c["row"]].as_py()
            x, sr = load_audio(io.BytesIO(cell["bytes"]))
            sf.write(out, x, sr, subtype="PCM_16")


if lock.exists() and not args.force:
    speakers = json.loads(lock.read_text(encoding="utf-8"))
    if any(not f.exists() for s in speakers for f, _ in voice_files(s)):
        fs, _ = hub_files(src["repo"], src["test_files"])
        save_voices(fs, speakers)
    print(f"Test set is already locked: {len(speakers)} speakers. Voice samples are ready.")
    raise SystemExit

people = {}  # speaker -> gender and clean clips
low, high = want["ref_seconds"]
per_gender = {"f": want["speakers"] - want["speakers"] // 2, "m": want["speakers"] // 2}


def enough():
    return all(sum(p["gender"] == g for p in people.values()) >= n for g, n in per_gender.items())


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
                    p = people.setdefault(str(r[src["speaker"]]), dict(gender=gender, clips=[]))
                    p["clips"].append(dict(text=r[text_col], snr=round(snr, 1), file=path, group=g, row=i))
    if enough():
        break
if not enough():
    stop("Not enough clean speakers. Lower testset.min_snr in config.yaml.")

for p in people.values():
    clips = sorted(p["clips"], key=lambda c: -c["snr"])
    # People will read the text of the second clip, so it must be clean.
    second = [c for c in clips[1:] if prepare_text(c["text"])[1] is None and c["text"] != clips[0]["text"]]
    p["clips"] = clips[:1] + second[:1]
chosen = []
for g, n in per_gender.items():
    names = sorted((s for s, p in people.items() if p["gender"] == g),
                   key=lambda s: (-len(people[s]["clips"]), order_key(cfg["seed"], s)))
    chosen += [dict(speaker=s, **people[s]) for s in names[:n]]
save_voices(fs, chosen)
lock.write_text(json.dumps(chosen, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"Locked {len(chosen)} test speakers: {per_gender['f']} female, {per_gender['m']} male. "
      f"{sum(len(s['clips']) > 1 for s in chosen)} have a second real recording.\nSaved: {lock}")
