"""Step 3: automatic scores and listening pages.

python scripts/03_score.py --name baseline
python scripts/03_score.py --name run1_step300 --against baseline
"""
import random

from common import load_audio, read_csv, start, stop, text_mismatch, write_csv
from pages import write_page

args, cfg, P = start(__doc__,
                     ("--name", dict(required=True)),
                     ("--against", dict(default=None, help="older result to compare with")))
out = P.results / args.name
rows = read_csv(out / "clips.csv")
if not rows:
    stop(f"No clips in {out}. Run 02_generate.py --name {args.name} first.")
old_dir = P.results / args.against if args.against else None
old = {r["id"]: r for r in read_csv(old_dir / "scores.csv")} if old_dir else {}
if args.against and set(old) != {r["id"] for r in rows}:
    stop(f"'{args.against}' has no scores for the same clips. Generate and score it first.")

from ai_models import Listener, VoiceMatcher  # noqa: E402

clips = [load_audio(out / "clips" / f"{r['id']}.wav") for r in rows]
heard = Listener(str(P.models / "whisper")).write(clips)
voice, real = VoiceMatcher(str(P.models / "voice")), {}
for r, clip, h in zip(rows, clips, heard):
    ref = P.testset / "refs" / f"{r['speaker']}.wav"
    if r["speaker"] not in real:
        real[r["speaker"]] = voice.numbers(*load_audio(ref))
    r["heard"] = h
    r["word_errors"] = round(text_mismatch(r["text"], h)[0], 3)
    r["voice_match"] = round(float(voice.numbers(*clip) @ real[r["speaker"]]), 3)
write_csv(out / "scores.csv", rows)


def average(table, lang, key):
    values = [float(r[key]) for r in table if r["lang"] == lang]
    return sum(values) / max(1, len(values))


print("\nAUTOMATIC SCORES (a guide only; your ears decide)")
for lang in ("hindi", "hinglish"):
    for key, good in (("voice_match", "higher is better"), ("word_errors", "lower is better")):
        now = average(rows, lang, key)
        change = f"  (was {average(old.values(), lang, key):.3f})" if old else ""
        print(f"  {lang:9} {key:12} {now:.3f}{change}   {good}")

rng = random.Random(cfg["seed"])
ref_of = lambda r: P.testset / "refs" / f"{r['speaker']}.wav"  # noqa: E731
some = rng.sample(rows, min(cfg["listen"]["score_clips"], len(rows)))
write_page(out / "listen_scores.html", f"Score the voice: {args.name}",
           "Play the real voice, then the model. Give 1 (bad) to 5 (perfect). "
           "Similarity: same person? Naturalness: real human? Pronunciation: all words correct?",
           "score", [dict(id=r["id"], text=r["text"], lang=r["lang"],
                          audio=[["Real voice", ref_of(r)], ["Model", out / "clips" / f"{r['id']}.wav"]]) for r in some])
print(f"\nOpen in your browser: {out / 'listen_scores.html'}")
if old:
    items = []
    for r in rng.sample(rows, min(cfg["listen"]["ab_pairs"], len(rows))):
        new_side = rng.choice("AB")
        files = {new_side: out, "BA"["AB".index(new_side)]: old_dir}
        items.append(dict(id=r["id"], text=r["text"], lang=r["lang"], new=new_side, audio=[["Real voice", ref_of(r)]]
                          + [[f"Voice {x}", files[x] / "clips" / f"{r['id']}.wav"] for x in "AB"]))
    write_page(out / "listen_compare.html", "Which voice is better?",
               "One voice is the old model and one is the new model. You are not told which. Pick the better one.",
               "ab", items)
    print(f"Open in your browser: {out / 'listen_compare.html'}")
