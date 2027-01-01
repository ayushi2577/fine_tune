"""Step 8: train the LoRA with VoxCPM2's own training script. Continues if stopped.

python scripts/08_train.py --run run1
"""
import math
import subprocess
import sys

import yaml

from common import get_run, read_jsonl, start, stop

args, cfg, P = start(__doc__, ("--run", dict(default="run1")))
get_run(cfg, args.run)
t, data, out = cfg["train"], P.manifests / args.run, P.runs / args.run
rows, val = read_jsonl(data / "train.jsonl"), read_jsonl(data / "val.jsonl")
trainer = P.voxcpm_code / "scripts" / "train_voxcpm_finetune.py"
if not rows:
    stop("No training file. Run 06_build_dataset.py first.")
if not trainer.exists():
    stop("VoxCPM code not found. Run 00_setup.sh first.")

batch, accum = (1, 1) if args.test else (t["batch_size"], t["grad_accum_steps"])
steps = 4 if args.test else math.ceil(len(rows) / (batch * accum)) * t["passes"]
every = 2 if args.test else t["save_every"]
settings = dict(
    pretrained_path=str(P.models / "voxcpm2"),
    train_manifest=str(data / "train.jsonl"),
    val_manifest=str(data / "val.jsonl") if val else "",
    sample_rate=16000, out_sample_rate=48000,
    batch_size=batch, grad_accum_steps=accum, num_workers=4, preprocessing_num_workers=4,
    num_iters=steps, max_steps=steps, warmup_steps=min(100, max(1, steps // 5)),
    log_interval=1 if args.test else 10, valid_interval=every, save_interval=every,
    learning_rate=t["learning_rate"], weight_decay=0.01, max_batch_tokens=8192, max_grad_norm=1.0,
    save_path=str(out / "checkpoints"), tensorboard=str(out / "logs"),
    lambdas={"loss/diff": 1.0, "loss/stop": 1.0},
    lora=dict(enable_lm=True, enable_dit=True, enable_proj=False, r=t["rank"], alpha=t["rank"], dropout=0.0),
)
out.mkdir(parents=True, exist_ok=True)
file = out / "train_config.yaml"
text = yaml.safe_dump(settings, sort_keys=False)
if file.exists() and file.read_text(encoding="utf-8") != text and (out / "checkpoints" / "latest").exists():
    stop(f"{out} was trained with other data or settings. Rename that folder first, so runs do not get mixed.")
file.write_text(text, encoding="utf-8")
print(f"{len(rows)} clips, {steps} steps, a copy saved every {every} steps in {out / 'checkpoints'}")
code = subprocess.run([sys.executable, str(trainer), "--config_path", str(file)], cwd=P.voxcpm_code).returncode
if code:
    stop(f"Training failed (code {code}). If it ran out of memory: set batch_size 4 and grad_accum_steps 4.")
print("\nTraining finished. Next: make and score clips for 2 or 3 saved copies (see README).")
