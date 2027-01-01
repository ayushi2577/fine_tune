"""Step 2: make the test clips. Use it for the baseline and after every run.

python scripts/02_generate.py --name baseline
python scripts/02_generate.py --name run1_step300 --lora runs/run1/checkpoints/step_0000300
"""
import json
import time
from pathlib import Path

import soundfile as sf

from common import read_csv, start, stop, write_csv

args, cfg, P = start(__doc__,
                     ("--name", dict(required=True, help="folder name inside results/")),
                     ("--lora", dict(default=None, help="LoRA checkpoint folder")))
lock = P.testset / "speakers.json"
if not lock.exists():
    stop("Run 01_pick_testset.py first.")
speakers = json.loads(lock.read_text(encoding="utf-8"))
sentences = read_csv(P.sentences)
pool = {lang: [s for s in sentences if s["lang"] == lang] for lang in ("hindi", "hinglish")}

# Every speaker gets a mix of Hindi and Hinglish. The plan is the same for every model.
plan, used = [], {"hindi": 0, "hinglish": 0}
for k, spk in enumerate(speakers):
    for j in range(cfg["testset"]["sentences_per_speaker"]):
        lang = ("hindi", "hinglish")[(j + k) % 2]
        s = pool[lang][used[lang] % len(pool[lang])]
        used[lang] += 1
        plan.append((spk["speaker"], s))

from voxcpm.core import VoxCPM  # noqa: E402  (slow to load)
from voxcpm.model.voxcpm import LoRAConfig  # noqa: E402

extra = {}
if args.lora:
    lora = Path(args.lora).resolve()
    info = lora / "lora_config.json"
    if not info.exists():
        stop(f"{lora} is not a LoRA checkpoint folder (no lora_config.json).")
    # The saved settings are needed. Without them the LoRA loads with the wrong size.
    extra = dict(lora_config=LoRAConfig(**json.loads(info.read_text(encoding="utf-8"))["lora_config"]),
                 lora_weights_path=str(lora))
model = VoxCPM.from_pretrained(str(P.models / "voxcpm2"), load_denoiser=False, optimize=not args.test, **extra)
sr = model.tts_model.sample_rate

out = P.results / args.name
(out / "clips").mkdir(parents=True, exist_ok=True)
rows = []
for n, (spk, s) in enumerate(plan):
    ref, wav_path = P.testset / "refs" / f"{spk}.wav", out / "clips" / f"{n:02d}_{s['id']}.wav"
    t = time.time()
    wav = model.generate(text=s["text"], reference_wav_path=str(ref), seed=cfg["seed"] + n, **cfg["generate"])
    took, secs = time.time() - t, len(wav) / sr
    sf.write(wav_path, wav, sr, subtype="PCM_16")
    rows.append(dict(id=f"{n:02d}_{s['id']}", lang=s["lang"], speaker=spk, text=s["text"],
                     seconds=round(secs, 2), speed=round(took / max(secs, 0.01), 2)))
    print(f"{n + 1}/{len(plan)}  {secs:.1f}s of audio, took {took:.1f}s")
write_csv(out / "clips.csv", rows)
later = rows[1:] or rows  # the first clip includes warm-up time
print(f"\nSaved {len(rows)} clips in {out}\n"
      f"Speed: {sum(r['speed'] for r in later) / len(later):.2f} seconds of work per second of audio (under 1 = real time)")
