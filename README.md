# VoxCPM2 fine-tuning for Hindi and Hinglish

This project improves the VoxCPM2 voice model so it speaks better Hindi and Hinglish and copies voices more closely.

**How it works:** test the original model → prepare 5 hours of data → train a small add-on (LoRA) → test again → compare.

| Part | What you do | How often |
|---|---|---|
| [A. Setup](#part-a-setup) | Install everything | Once |
| [B. Quick test](#part-b-quick-test) | Check that every step works | Once |
| [C. Baseline](#part-c-baseline) | People rate the original model | Once |
| [D. Prepare data](#part-d-prepare-the-data) | Download and clean 5 hours | Every run |
| [E. Train](#part-e-train) | Train the LoRA | Every run |
| [F. Compare and decide](#part-f-compare-and-decide) | Is the new model better? | Every run |

Do the parts in this order. Run all commands on the **GPU machine**, inside the project folder.

---

## Before you start

| You need | Details |
|---|---|
| GPU | NVIDIA, 24 GB or more (we use an L40 with 48 GB) |
| System | Linux with Python 3.10 or 3.11, `git` and `tmux` |
| Disk | 100 GB free |
| Internet | To download models and data |
| Hugging Face account | Free |

**Do these on the Hugging Face website:**

1. Open [IndicVoices-R](https://huggingface.co/datasets/ai4bharat/indicvoices_r) and accept the terms.
2. Open [Rasa](https://huggingface.co/datasets/ai4bharat/Rasa) and accept the terms.
3. Go to **Settings → Access Tokens** and create a token of type **Read**. Keep it private.

---

## Part A: Setup

**1. Get the code**

```bash
git clone https://github.com/ayushi2577/fine_tune.git finetune
cd finetune
```

**2. Start the installation**

```bash
bash scripts/00_setup.sh
```

The first time, it installs the packages and then stops with **"not logged in"**. This is normal.

**3. Log in to Hugging Face** and paste your token when asked

```bash
source .venv/bin/activate
hf auth login
```

**4. Run the setup again** to download the models (about 8 GB)

```bash
bash scripts/00_setup.sh
```

✅ **Done when you see:** `READY`

> **Every time you open a new terminal**, run these first:
> ```bash
> cd finetune
> source .venv/bin/activate
> ```

---

## Part B: Quick test

This runs every step with only a few clips. It finds problems early. It uses a separate `_test` folder, so it does not touch the real work.

Run the commands **one by one**:

```bash
python scripts/01_pick_testset.py --test
python scripts/02_generate.py --test --name baseline
python scripts/03_score.py --test --name baseline
python scripts/09_review_pack.py --test --round baseline --models baseline
python scripts/04_download.py --test
python scripts/05_clean.py --test
python scripts/06_build_dataset.py --test
python scripts/07_listen_page.py --test
python scripts/08_train.py --test
```

✅ **Done when:** all 9 commands finish without `STOPPED` or an error. A `WARNING` about too few clips is fine here.

❌ **If one fails:** fix it before going on. See [Problems](#problems-and-fixes).

---

## Part C: Baseline

The baseline is the score of the **original model**. Without it, we cannot know if training helped.

**1. Pick 10 test speakers.** They are locked and never used for training.

```bash
python scripts/01_pick_testset.py
```

Keep a copy of `testset/speakers.json`. **Never change it**, or old and new scores cannot be compared.

**2. Make 50 clips with the original model**

```bash
python scripts/02_generate.py --name baseline
```

**3. Get the automatic scores**

```bash
python scripts/03_score.py --name baseline
```

**4. Make the zip for people to rate**

```bash
python scripts/09_review_pack.py --round baseline --models baseline
```

Send `results/review_packs/review_pack_baseline.zip` to the person who runs the rating app. It has the 50 clips, the 10 original voices and 5 hidden real recordings.

**While people are rating, start [Part D](#part-d-prepare-the-data).** It does not need the scores.

**5. Load the scores.** When you get the Excel file back, put it in the project folder and run:

```bash
python scripts/10_read_scores.py --file ratings.xlsx --round baseline
```

✅ **Done when:** it says `baseline is set as the score to beat`.

**If it says `already reaches the target`, stop here.** This training is not needed.

### How people score

Each clip gets 1 (very bad) to 5 (excellent). People do not know which model they hear.

| Score | Question | Importance |
|---|---|---|
| Similarity | Same person, speaking the same way? | 40% |
| Naturalness | Sounds like a real human? | 30% |
| Pronunciation | Are all Hindi and English words correct? | 30% |

The hidden real recordings show what score a real human gets. The target is 4.5, or 0.2 below the real recordings if that is lower.

---

## Part D: Prepare the data

These jobs can take a while. Start `tmux` first, so they continue even if your connection drops:

```bash
tmux new -s work
source .venv/bin/activate
```

To leave it running, press `Ctrl+B`, then `D`. To come back, run `tmux attach -t work`.

**1. Download about 8 hours of raw audio**

```bash
python scripts/04_download.py --run run1
```

**2. Clean it.** This removes noisy clips and clips where the text does not match the audio.

```bash
python scripts/05_clean.py
```

**3. Pick the best 5 hours and make the training files**

```bash
python scripts/06_build_dataset.py --run run1
```

If it says **"not enough clean clips"**, download more and repeat steps 2 and 3:

```bash
python scripts/04_download.py --run run1 --extra 2.2
```

**4. Listen to the 12 most doubtful clips** (about 5 minutes)

```bash
python scripts/07_listen_page.py --run run1
```

Copy `data/manifests/run1/listen_check.html` to your PC and open it. Mark each clip **good** or **bad**.

| Bad clips | What to do |
|---|---|
| 0 to 3 | ✅ Go to Part E |
| 4 or more | Lower both `max_mismatch` values in `config.yaml`, run `python scripts/05_clean.py --redo`, then repeat steps 3 and 4 |

---

## Part E: Train

```bash
python scripts/08_train.py --run run1
```

- Run it inside `tmux`.
- It saves a copy of the LoRA every 100 steps in `runs/run1/checkpoints/`.
- If it stops, run the same command again. It continues from the last saved copy.

✅ **Done when you see:** `Training finished`

---

## Part F: Compare and decide

**1. See the saved copies**

```bash
ls runs/run1/checkpoints
```

**2. Test the last 2 or 3 copies.** More training is not always better. For example, for step 300:

```bash
python scripts/02_generate.py --name run1_step300 --lora runs/run1/checkpoints/step_0000300
python scripts/03_score.py --name run1_step300 --against baseline
```

Do the same for the other copies. Change `300` to the other step number in both commands.

Pick the best copy: a higher `voice_match`, lower `word_errors`, and it must sound good to you. Open its `listen_compare.html` to check. [How to copy it](#how-to-open-the-listening-pages)

**3. Make the zip for people to rate.** Write the **best model so far first** and the **new model second**:

```bash
python scripts/09_review_pack.py --round run1 --models baseline run1_step300
```

Send `results/review_packs/review_pack_run1.zip` and wait for the Excel file.

**4. Load the scores and get the decision**

```bash
python scripts/10_read_scores.py --file ratings.xlsx --round run1
```

| It says | What to do |
|---|---|
| `STOP ... reached the target` | 🎉 Finished |
| `FIX` | Something got worse. Change the data or settings and repeat this run |
| `GO ON` | The new model is better. Do the next run |
| `NOT CLEAR` | Ask 3 or more extra people to rate |
| `STOP: almost no change` | More data is not helping |

**5. Save your best LoRA.** Copy its folder from `runs/` to a safe place. It is **not** saved on GitHub.

### Next run

Repeat Parts D, E and F with `run2` in place of `run1`.

| Run | Total data |
|---|---|
| `run1` | 5 hours |
| `run2` | 10 hours |
| `run3` | 25 hours |

---

## How to open the listening pages

Each page is one file with the audio inside. Run this **on your own PC**, not on the GPU machine:

```bash
scp USER@GPU_MACHINE:finetune/data/manifests/run1/listen_check.html .
```

Replace `USER@GPU_MACHINE` with your login, and change the path for other files, such as the zip. Then double-click the page.

---

## Problems and fixes

| Message | Fix |
|---|---|
| `not logged in` | Run `hf auth login`, then the setup again |
| `No access to ...` | Accept the dataset terms on Hugging Face with the same account |
| `No GPU found` or `PyTorch cannot use the GPU` | Run `nvidia-smi`. If it fails, the GPU driver needs fixing |
| `need Python 3.10 or 3.11` | Install it, then run `PYTHON=python3.11 bash scripts/00_setup.sh` |
| `No module named ...` | Run `source .venv/bin/activate` |
| `has no column ...` | The dataset changed. Use the names shown in the message to fix `config.yaml` |
| Out of memory in training | In `config.yaml`, set `batch_size: 4` and `grad_accum_steps: 4` |
| `was trained with other data or settings` | Rename the old folder, for example `runs/run1` to `runs/run1_old` |
| `no 'Scores' tab` | Use the new Google Sheet script. In Google Sheets use **File → Download → Microsoft Excel** |
| Download or cleaning stopped | Run the same command again. It continues |

---

## What is in this project

| File or folder | What it is |
|---|---|
| `config.yaml` | All settings. Change this, not the scripts |
| `scripts/` | The code. Scripts `00` to `10`, in the order of this page |
| `testset/sentences.csv` | The test sentences |
| `scripts/hinglish_words.csv` | English words to write in English letters, such as मोबाइल → mobile. You can add more |
| `models/`, `data/`, `runs/`, `results/` | Made on the GPU machine. Never pushed to GitHub |

**Never push to GitHub:** your Hugging Face token, voice recordings or trained models.

---

## Good to know

- Automatic scores check only voice match and words. They do **not** check naturalness, so a person must listen.
- The hours and score limits are our own starting values. Change them if the results show a reason to.
- The code was tested with fake data. The full run on a real GPU has not been done yet, so do not skip Part B.

**Data used**

| Dataset | Used for | Licence |
|---|---|---|
| [IndicVoices-R](https://huggingface.co/datasets/ai4bharat/indicvoices_r) by AI4Bharat | Hindi, many voices | CC BY 4.0 |
| [Rasa](https://huggingface.co/datasets/ai4bharat/Rasa) by AI4Bharat | Clear, expressive Hindi | CC BY 4.0 |
| [MUCS Hindi-English](https://www.openslr.org/104/), loaded from [this copy](https://huggingface.co/datasets/dianavdavidson/MUCS-Hinglish) | Hinglish | CC BY-SA 4.0. Check the share-alike rule before commercial use |
