"""Step 5: clean the clips and check that text and audio match. Continues if stopped.

python scripts/05_clean.py
"""
import csv
from collections import Counter

import numpy as np
import soundfile as sf

from common import (english_share, load_audio, prepare_audio, prepare_text, read_csv, read_jsonl, start, stop,
                    test_speaker_ids, text_mismatch)

FIELDS = ["id", "source", "speaker", "gender", "style", "status", "reason", "text", "heard", "mismatch",
          "doubt", "snr", "duration", "english", "path"]
args, cfg, P = start(__doc__, ("--redo", dict(action="store_true", help="clean everything again with new limits")))
limits, table = cfg["clean"], P.clean / "metadata.csv"
blocked = test_speaker_ids(P)
(P.clean / "voices").mkdir(parents=True, exist_ok=True)
if args.redo and table.exists():
    table.replace(table.with_name("metadata_old.csv"))
done = {r["id"] for r in read_csv(table)}
todo = [r for s in cfg["sources"] for r in read_jsonl(P.raw / f"{s}.jsonl") if r["id"] not in done]
if not todo and not done:
    stop("No raw clips. Run 04_download.py first.")
print(f"{len(todo)} clips to clean, {len(done)} already done")

if todo:
    from ai_models import Listener, VoiceMatcher

    listener, voice = Listener(str(P.models / "whisper")), VoiceMatcher(str(P.models / "voice"))
    new = not table.exists()
    with open(table, "a", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, FIELDS)
        if new:
            out.writeheader()
        for k in range(0, len(todo), 64):
            rows, good = [], []
            for r in todo[k: k + 64]:
                text, reason = prepare_text(r["text"])
                row = {c: r.get(c) for c in ("id", "source", "speaker", "gender", "style", "duration")}
                row.update(text=text, status="removed", reason=reason)
                rows.append(row)
                if r["speaker"] in blocked:
                    row["reason"] = reason = "test_speaker"
                if reason:
                    continue
                x, sr = load_audio(P.raw / r["source"] / f"{r['id']}.wav")
                x, snr, row["reason"] = prepare_audio(x, sr, limits)
                row.update(snr=round(snr, 1), duration=round(len(x) / sr, 2))
                if not row["reason"]:
                    good.append((row, x, sr))
            heard = listener.write([(x, sr) for _, x, sr in good])
            for (row, x, sr), h in zip(good, heard):
                mismatch, mixed = text_mismatch(row["text"], h)
                limit = limits["max_mismatch_hinglish" if mixed else "max_mismatch_hindi"]
                row.update(heard=h, mismatch=round(mismatch, 3), doubt=round(mismatch / limit, 3))
                if mismatch > limit:
                    row["reason"] = "text_mismatch"
                    continue
                path = P.clean / row["source"] / f"{row['id']}.wav"
                path.parent.mkdir(exist_ok=True)
                sf.write(path, x, sr, subtype="PCM_16")
                np.save(P.clean / "voices" / f"{row['id']}.npy", voice.numbers(x, sr))
                row.update(status="ok", reason="", english=round(english_share(row["text"]), 2), path=str(path))
            out.writerows(rows)
            f.flush()
            print(f"  {min(k + 64, len(todo))} / {len(todo)}")

rows = read_csv(table)
print("\nRESULT")
for s in cfg["sources"]:
    mine = [r for r in rows if r["source"] == s]
    ok = [r for r in mine if r["status"] == "ok"]
    why = Counter(r["reason"] for r in mine if r["status"] != "ok").most_common(5)
    mixed = sum(float(r["english"] or 0) > 0 for r in ok) / max(1, len(ok))
    print(f"  {s}: kept {len(ok)} of {len(mine)} clips = {sum(float(r['duration']) for r in ok) / 3600:.2f} h, "
          f"{mixed:.0%} have English words. Removed: {dict(why)}")
print("\nNext: 06_build_dataset.py. If there are too few hours, run 04_download.py with a bigger --extra first.")
