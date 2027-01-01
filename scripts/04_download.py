"""Step 4: download raw clips for a run. If it stops, run it again and it continues.

python scripts/04_download.py --run run1
"""
import io
import json

import soundfile as sf

from common import (get_run, hub_files, load_audio, need_columns, open_parquet, order_key, pick_text_column,
                    read_group, read_jsonl, start, stop, test_speaker_ids)

args, cfg, P = start(__doc__,
                     ("--run", dict(default="run1")),
                     ("--extra", dict(type=float, default=None, help="raw hours per clean hour, e.g. 2.2")))
run, extra = get_run(cfg, args.run), args.extra or cfg["download_extra"]
blocked = test_speaker_ids(P)
low, high = cfg["clean"]["seconds"]


def number(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def download(name, hours):
    src, folder, log = cfg["sources"][name], P.raw / name, P.raw / f"{name}.jsonl"
    folder.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(log)
    have, target = sum(r["duration"] for r in rows), hours * extra * 3600
    ids, per_speaker = {r["id"] for r in rows}, {}
    for r in rows:
        per_speaker[r["speaker"]] = per_speaker.get(r["speaker"], 0) + r["duration"]
    cap = (src["minutes_per_speaker"] or 1e9) * 60 * extra
    print(f"\n{name}: have {have / 3600:.2f} h, need {target / 3600:.2f} h")
    if have >= target:
        return
    fs, files = hub_files(src["repo"], src["files"])
    numbered = sorted(enumerate(files), key=lambda f: order_key(cfg["seed"], f[1]))
    group_cap = max(60, target / 12)  # take a little from many places, for variety
    opened, turn, left = {}, 0, True
    with open(log, "a", encoding="utf-8", newline="\n") as out:
        while have < target and left:
            left = False
            for no, path in numbered:
                if have >= target:
                    break
                pf = opened.get(path) or opened.setdefault(path, open_parquet(fs, path))
                if turn >= pf.num_row_groups:
                    continue
                left = True
                group = sorted(range(pf.num_row_groups), key=lambda g: order_key(cfg["seed"], f"{path}:{g}"))[turn]
                prefix = f"{name}_{no:03d}_{group:03d}_"
                if any(i.startswith(prefix) for i in ids):
                    continue  # this part was already used
                text_col = pick_text_column(pf, src["text"], src["repo"])
                share_col, snr_col, spk_col = src.get("english_share"), src.get("snr"), src["speaker"]
                need_columns(pf, [share_col, snr_col, spk_col, "audio"], src["repo"])
                cols = [c for c in {text_col, share_col, snr_col, spk_col, "gender", "style", "duration"}
                        if c in pf.schema_arrow.names]
                wanted, planned = [], 0
                meta = read_group(pf, group, cols, path).to_pylist()
                for i in sorted(range(len(meta)), key=lambda i: order_key(cfg["seed"], f"{prefix}{i}")):
                    m = meta[i]
                    secs = number(m.get("duration"))
                    speaker = str(m[spk_col]) if spk_col else f"{name}_{str(m.get('gender')).lower()}"
                    share = number(m.get(share_col)) if share_col else None
                    if (speaker in blocked or (secs and not low <= secs <= high)
                            or (snr_col and (number(m[snr_col]) or 0) < src["min_snr"])
                            or (share_col and not src["min_english"] <= (share or 0) <= src["max_english"])
                            or per_speaker.get(speaker, 0) >= cap):
                        continue
                    wanted.append((i, m, speaker))
                    per_speaker[speaker] = per_speaker.get(speaker, 0) + (secs or 7)
                    planned += secs or 7
                    if planned >= min(group_cap, target - have + 60):
                        break
                if not wanted:
                    continue
                audio = read_group(pf, group, ["audio"], path).column("audio")
                for i, m, speaker in wanted:
                    cell = audio[i].as_py()
                    if not cell or not cell.get("bytes"):
                        stop(f"{path} has no audio data inside. Tell Claude about this message.")
                    x, sr = load_audio(io.BytesIO(cell["bytes"]))
                    secs = len(x) / sr
                    if not low <= secs <= high:
                        continue
                    cid = f"{prefix}{i:05d}"
                    sf.write(folder / f"{cid}.wav", x, sr, subtype="PCM_16")
                    out.write(json.dumps(dict(id=cid, source=name, speaker=speaker, gender=m.get("gender"),
                                              style=m.get("style"), text=m[text_col], duration=round(secs, 2)),
                                         ensure_ascii=False) + "\n")
                    have += secs
                    ids.add(cid)
                out.flush()
                print(f"  {have / 3600:.2f} / {target / 3600:.2f} h")
            turn += 1
    if have < target:
        print(f"  WARNING: only {have / 3600:.2f} h found. Raise minutes_per_speaker in config.yaml for more.")


for source, wanted_hours in run["hours"].items():
    if source not in cfg["sources"]:
        stop(f"'{source}' is in runs but not in sources (config.yaml).")
    download(source, wanted_hours)
print("\nDownload finished. Next: 05_clean.py")
