"""Step 9: make one zip with clips for people to rate in the review_tts app.

First time, all 50 clips of the original model:
  python scripts/09_review_pack.py --round baseline --models baseline
After a run, the best model so far against the new one (25 sentences each):
  python scripts/09_review_pack.py --round run1 --models baseline run1_step300
"""
import io
import json
import random
import re
import zipfile

import soundfile as sf

from common import even_volume, load_audio, prepare_text, read_csv, start, stop

REAL = "Real recording"
args, cfg, P = start(__doc__,
                     ("--round", dict(required=True, help="name of this rating round, e.g. baseline or run1")),
                     ("--models", dict(required=True, nargs="+", help="1 or 2 folder names inside results/")))
if not re.fullmatch(r"[A-Za-z0-9_-]{1,30}", args.round):
    stop("Use only letters, numbers, - and _ in the round name.")
if len(set(args.models)) != len(args.models) or len(args.models) > 2:
    stop("Give 1 model, or 2 different models.")
lock = P.testset / "speakers.json"
if not lock.exists():
    stop("Run 01_pick_testset.py first.")
speakers = json.loads(lock.read_text(encoding="utf-8"))
tables = {m: read_csv(P.results / m / "clips.csv") for m in args.models}
for m, rows in tables.items():
    if not rows:
        stop(f"No clips for '{m}'. Run 02_generate.py --name {m} first.")
first = tables[args.models[0]]
if any([r["id"] for r in rows] != [r["id"] for r in first] for rows in tables.values()):
    stop("The two models do not have the same clips. Generate them again with the same test set.")

number = {s["speaker"]: f"Speaker {k + 1:02d}" for k, s in enumerate(speakers)}
wanted = {r["id"] for r in first}
if len(args.models) == 2:  # half of the sentences, still half Hindi and half Hinglish
    wanted = set()
    for k, s in enumerate(speakers):
        mine = [r["id"] for r in first if r["speaker"] == s["speaker"]]
        wanted |= set(mine[:2] if k % 2 else mine[:3] if k % 4 == 0 else mine[1:4])

entries = [(r["speaker"], r["lang"], r["text"], m, P.results / m / "clips" / f"{r['id']}.wav", r["id"])
           for m, rows in tables.items() for r in rows if r["id"] in wanted]
rng = random.Random(f"{cfg['seed']}:{args.round}")
with_second = [s for s in speakers if len(s["clips"]) > 1]
for s in rng.sample(with_second, min(cfg["review"]["real_clips"], len(with_second))):
    entries.append((s["speaker"], "hindi", prepare_text(s["clips"][1]["text"])[0], REAL,
                    P.testset / "refs" / f"{s['speaker']}_real.wav", f"real_{s['speaker']}"))
rng.shuffle(entries)  # so clip numbers give nothing away


def wav_bytes(path):
    x, sr = load_audio(path)
    buf = io.BytesIO()
    sf.write(buf, even_volume(x, sr, cfg["review"]["loudness_db"]), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


out = P.results / "review_packs" / f"review_pack_{args.round}.zip"
out.parent.mkdir(parents=True, exist_ok=True)
clips, used = [], []
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for n, (spk, lang, text, model, path, sentence) in enumerate(entries, 1):
        cid, voice = f"{args.round}_{n:03d}", "voice_" + number[spk][-2:]
        z.writestr(f"audio/{cid}.wav", wav_bytes(path))
        if voice not in used:
            used.append(voice)
            z.writestr(f"audio/{voice}.wav", wav_bytes(P.testset / "refs" / f"{spk}.wav"))
        clips.append(dict(id=cid, round=args.round, model=model, speaker=number[spk], voice=voice,
                          language=lang, sentence=sentence, text=text))
    z.writestr("clips.json", json.dumps(clips, ensure_ascii=False, indent=1))
(out.parent / f"order_{args.round}.json").write_text(json.dumps(args.models))  # old model first, new model second
print(f"{len(clips)} clips, {len(used)} voices, {out.stat().st_size / 1e6:.0f} MB")
if not any(c["model"] == REAL for c in clips):
    print("WARNING: no hidden real recordings, because no test speaker has a second clean clip.")
print(f"\nSend this file: {out}")
