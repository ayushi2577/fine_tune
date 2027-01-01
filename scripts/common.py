"""Shared helpers: settings, folders, text rules, audio rules, dataset reading."""
import argparse
import csv
import hashlib
import json
import re
import sys
import time
import unicodedata
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf
import yaml
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")


# ---------------------------------------------------------------- settings
def start(description, *options):
    """Read options and config.yaml. Returns (args, cfg, paths).

    --test uses a few clips and its own _test folder, so it never touches real work.
    """
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--test", action="store_true", help="quick check with a few clips")
    for name, kw in options:
        ap.add_argument(name, **kw)
    args = ap.parse_args()
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    base = (ROOT / cfg["work_dir"]).resolve()
    work = base / "_test" if args.test else base
    if args.test:
        cfg["testset"].update(speakers=2, sentences_per_speaker=2)
        for run in cfg["runs"].values():
            run["hours"] = {k: 0.04 for k in run["hours"]}
        cfg["dataset"]["val_share"] = 0.15
    paths = SimpleNamespace(
        models=base / "models",
        voxcpm_code=ROOT / "third_party" / "VoxCPM",
        sentences=ROOT / "testset" / "sentences.csv",
        testset=(work if args.test else ROOT) / "testset",
        raw=work / "data" / "raw",
        clean=work / "data" / "clean",
        manifests=work / "data" / "manifests",
        runs=work / "runs",
        results=work / "results",
    )
    return args, cfg, paths


def stop(message):
    sys.exit(f"\nSTOPPED: {message}\n")


def get_run(cfg, name):
    if name not in cfg["runs"]:
        stop(f"'{name}' is not in config.yaml. Choose one of: {', '.join(cfg['runs'])}")
    return cfg["runs"][name]


def order_key(seed, text):
    """Random-looking order that is the same every time."""
    return hashlib.md5(f"{seed}:{text}".encode()).hexdigest()


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_csv(path):
    if not Path(path).exists():
        return []
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_speaker_ids(paths):
    f = paths.testset / "speakers.json"
    if not f.exists():
        stop("The test set is not locked yet. Run 01_pick_testset.py first.")
    return {s["speaker"] for s in json.loads(f.read_text(encoding="utf-8"))}


# ---------------------------------------------------------------- text
DEVANAGARI = re.compile(r"[\u0900-\u097F]")
LATIN = re.compile(r"[A-Za-z]")
_words = None


def english_in_latin(text):
    """Write known English words in English letters, e.g. मोबाइल -> mobile."""
    global _words
    if _words is None:
        rows = read_csv(ROOT / "scripts" / "hinglish_words.csv")
        _words = {unicodedata.normalize("NFC", r["hindi"]): r["english"] for r in rows}
    return re.sub(r"[\u0900-\u0963\u0970-\u097F]+", lambda m: _words.get(m.group(), m.group()), text)


def prepare_text(text):
    """Returns (clean text, reason). Reason is set when the clip must be dropped."""
    t = unicodedata.normalize("NFC", text or "")
    t = re.sub(r"[\u200b\ufeff]", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    if not t:
        return "", "no_text"
    if re.search(r"[<>\[\]{}()]", t):
        return t, "text_has_tags"
    if re.search(r"[0-9\u0966-\u096F]", t):
        return t, "text_has_digits"
    if not DEVANAGARI.search(t):
        return t, "no_hindi"
    if any(c.isalpha() and not (DEVANAGARI.match(c) or LATIN.match(c)) for c in t):
        return t, "other_script"
    return english_in_latin(t), None


def english_share(text):
    words = re.findall(r"[A-Za-z']+|[\u0900-\u0963\u0970-\u097F]+", text)
    return sum(bool(LATIN.match(w)) for w in words) / max(1, len(words))


def _plain(text):
    t = unicodedata.normalize("NFD", text.lower())
    t = t.replace("\u093c", "").replace("\u0901", "\u0902")  # dot below, chandrabindu
    return "".join(c for c in t if c.isalnum() or "\u0900" <= c <= "\u0963")


_DEV_SOUND = dict(zip(
    "कखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसह\u0902",
    ["k", "k", "g", "g", "n", "C", "C", "j", "j", "n", "t", "t", "d", "d", "n", "t", "t", "d", "d",
     "n", "p", "p", "b", "b", "n", "", "r", "l", "v", "s", "s", "s", "", "n"]))
_LAT_SOUND = [("tion", "sn"), ("sh", "s"), ("ch", "C"), ("ck", "k"), ("ph", "p"), ("f", "p"), ("x", "ks"),
              ("q", "k"), ("w", "v"), ("z", "j"), ("m", "n")]


def _sound(text):
    """Consonant skeleton, so 'related' and 'रिलेटेड' look the same."""
    out = []
    for word in re.findall(r"[a-z]+|[\u0900-\u0963]+", unicodedata.normalize("NFD", text.lower())):
        if LATIN.match(word):
            for a, b in _LAT_SOUND:
                word = word.replace(a, b)
            word = re.sub(r"c(?=[eiy])", "s", word).replace("c", "k")
            word = re.sub(r"[aeiouyh]", "", word)
        else:
            word = "".join(_DEV_SOUND.get(c, "") for c in word.replace("\u0901", "\u0902"))
        out.append(word)
    return re.sub(r"(.)\1+", r"\1", "".join(out))


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        last, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (x != y))
    return row[-1]


def text_mismatch(expected, heard):
    """0 = same words, 1 = completely different. Returns (value, is_hinglish)."""
    mixed = bool(LATIN.search(expected) or LATIN.search(heard))
    a, b = (_sound(expected), _sound(heard)) if mixed else (_plain(expected), _plain(heard))
    return min(1.0, edit_distance(a, b) / max(1, len(a))), mixed


# ---------------------------------------------------------------- audio
def load_audio(source):
    x, sr = sf.read(source, dtype="float32", always_2d=True)
    return x.mean(axis=1), sr


def resample(x, sr, new_sr):
    if sr == new_sr:
        return x
    g = int(np.gcd(sr, new_sr))
    return resample_poly(x, new_sr // g, sr // g).astype("float32")


def _frames_db(x, sr):
    n = max(1, int(sr * 0.02))
    f = x[: len(x) // n * n].reshape(-1, n)
    return 20 * np.log10(np.sqrt((f ** 2).mean(axis=1)) + 1e-7), n


def even_volume(x, sr, target_db):
    """Make all clips equally loud, without clipping."""
    db, _ = _frames_db(x, sr)
    active = db[db > np.percentile(db, 95) - 35]
    gain = 10 ** ((target_db - 10 * np.log10((10 ** (active / 10)).mean())) / 20)
    return (x * min(gain, 0.97 / max(1e-4, np.abs(x).max()))).astype("float32")


def prepare_audio(x, sr, limits):
    """Trim, even out volume and check quality. Returns (audio, snr, reason)."""
    if sr < 16000:
        return x, 0.0, "low_sample_rate"
    if len(x) < sr or not np.isfinite(x).all() or np.abs(x).max() < 1e-4:
        return x, 0.0, "too_short_or_empty"
    if (np.abs(x) >= 0.999).mean() > limits["max_clipped"]:
        return x, 0.0, "clipped"
    x = x - x.mean()
    db, n = _frames_db(x, sr)
    loud = np.percentile(db, 95)
    snr = float(loud - np.percentile(db, 5))
    speech = np.where(db > loud - 35)[0]
    pad = int(limits["edge_silence"] * sr)
    x = x[max(0, speech[0] * n - pad): min(len(x), (speech[-1] + 1) * n + pad)]
    low, high = limits["seconds"]
    if not low <= len(x) / sr <= high:
        return x, snr, "bad_length"
    if snr < limits["min_snr"]:
        return x, snr, "noisy"
    return even_volume(x, sr, limits["loudness_db"]), snr, None


# ---------------------------------------------------------------- Hugging Face files
def hub_files(repo, pattern):
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    files = sorted(fs.glob(f"datasets/{repo}/{pattern}"))
    if not files:
        stop(f"No files found in {repo} ({pattern}). Check your login and that you accepted its terms.")
    return fs, files


def hub_retry(action, what):
    """Try 4 times, because long downloads sometimes drop."""
    for attempt in range(4):
        try:
            return action()
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"
            if any(s in msg for s in ("GatedRepo", "401 Client", "403 Client", "restricted")):
                stop(f"No access to {what}.\nAccept its terms on Hugging Face, then run: hf auth login")
            if attempt == 3:
                raise
            print(f"  retry {attempt + 1} for {what}: {msg[:120]}")
            time.sleep(5 * (attempt + 1))


def open_parquet(fs, path):
    import pyarrow.parquet as pq

    return hub_retry(lambda: pq.ParquetFile(fs.open(path, "rb")), path)


def read_group(pf, group, columns, what):
    return hub_retry(lambda: pf.read_row_group(group, columns=columns), what)


def need_columns(pf, wanted, repo):
    have = pf.schema_arrow.names
    missing = [c for c in wanted if c and c not in have]
    if missing:
        stop(f"{repo} has no column {missing}. It has: {have}\nFix the names in config.yaml.")


def pick_text_column(pf, names, repo):
    have = pf.schema_arrow.names
    for n in names:
        if n in have:
            return n
    stop(f"{repo} has none of the text columns {names}. It has: {have}\nFix the names in config.yaml.")
