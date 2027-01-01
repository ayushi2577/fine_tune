# VoxCPM2 Hindi + Hinglish fine-tuning

Code for the plan in `VoxCPM2_FineTuning_Plan.md`. Write the code on the PC, run it on the GPU machine.

## You need

- Linux, NVIDIA GPU with 24 GB or more (we use an L40), Python 3.10 or 3.11
- About 60 GB free disk (100 GB is safer) and internet
- A Hugging Face account that accepted the terms of
  [IndicVoices-R](https://huggingface.co/datasets/ai4bharat/indicvoices_r) and
  [Rasa](https://huggingface.co/datasets/ai4bharat/Rasa)

## 1. Install (once)

```bash
git clone <your repo link> finetune && cd finetune
bash scripts/00_setup.sh
```

If it says "not logged in", run `source .venv/bin/activate && hf auth login`, paste your **read** token, and run it again.
Never write the token in a file here.

## 2. Quick test (do this first)

Runs every step with a few clips, in a separate `_test` folder.

```bash
source .venv/bin/activate
python scripts/01_pick_testset.py --test
python scripts/02_generate.py --test --name baseline
python scripts/03_score.py --test --name baseline
python scripts/04_download.py --test
python scripts/05_clean.py --test
python scripts/06_build_dataset.py --test
python scripts/07_listen_page.py --test
python scripts/08_train.py --test
```

## 3. Real work

Use `tmux` so long jobs keep running if the connection drops.

| # | Command | Then |
|---|---|---|
| 1 | `python scripts/01_pick_testset.py` | Push `testset/speakers.json` to GitHub, so the lock is saved |
| 2 | `python scripts/02_generate.py --name baseline` | |
| 3 | `python scripts/03_score.py --name baseline` | Open `results/baseline/listen_scores.html` and score |
| 4 | `python scripts/04_download.py --run run1` | |
| 5 | `python scripts/05_clean.py` | Read the result: hours kept and why clips were removed |
| 6 | `python scripts/06_build_dataset.py --run run1` | |
| 7 | `python scripts/07_listen_page.py --run run1` | Open `data/manifests/run1/listen_check.html` |
| 8 | `python scripts/08_train.py --run run1` | |

The pages are single files. Copy them to your PC and open them in a browser.

## 4. Choose the best copy and compare

Do this for the last 2 or 3 saved copies:

```bash
python scripts/02_generate.py --name run1_step300 --lora runs/run1/checkpoints/step_0000300
python scripts/03_score.py --name run1_step300 --against baseline
```

Open `listen_compare.html` and `listen_scores.html` for the best one. Then use section 8 of the plan to decide.

For the next run, repeat steps 4 to 8 with `--run run2`.

## Good to know

- All settings are in `config.yaml`.
- Automatic scores check voice match and words. They do **not** measure naturalness, so a person must listen.
- `scripts/hinglish_words.csv` lists English words to write in English letters. Add more when you see them.
- Rasa has no speaker names, so all its clips go to training and its cloning pairs are matched by sound.
- Git ignores audio, models and results. Back up your best LoRA folder yourself.

## Data credits

IndicVoices-R and Rasa by AI4Bharat (CC BY 4.0). MUCS Hindi-English, openslr.org/104 (CC BY-SA 4.0), loaded from the
copy at `dianavdavidson/MUCS-Hinglish`. Check the share-alike rule before commercial use.
