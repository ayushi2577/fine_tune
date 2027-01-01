"""The two checking models: Whisper (what was said) and WavLM (whose voice)."""
import re

import numpy as np
import torch

from common import resample, stop


def _device():
    if not torch.cuda.is_available():
        stop("No GPU found. Run this on the L40 machine.")
    return "cuda"


class Listener:
    """Writes down what it hears in a clip."""

    def __init__(self, path, batch_size=16):
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        self.batch_size = batch_size
        self.processor = AutoProcessor.from_pretrained(path)
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(path).to(_device(), torch.float16).eval()
        # Make it write numbers as words, because our texts have no digits.
        vocab = self.processor.tokenizer.get_vocab()
        digits = [i for t, i in vocab.items() if re.search(r"\d", t) and not t.startswith("<|")]
        gen = self.model.generation_config
        gen.suppress_tokens = sorted(set(gen.suppress_tokens or []) | set(digits))

    @torch.inference_mode()
    def write(self, clips):
        """clips: list of (audio, sample_rate), each up to 30 seconds."""
        out = []
        for i in range(0, len(clips), self.batch_size):
            part = [resample(x, sr, 16000) for x, sr in clips[i: i + self.batch_size]]
            feats = self.processor(part, sampling_rate=16000, return_tensors="pt").input_features
            ids = self.model.generate(feats.to("cuda", torch.float16), language="hi", task="transcribe",
                                      max_new_tokens=430)
            out += [t.strip() for t in self.processor.batch_decode(ids, skip_special_tokens=True)]
        return out


class VoiceMatcher:
    """Turns a voice into numbers, so two voices can be compared."""

    def __init__(self, path):
        from transformers import AutoFeatureExtractor, WavLMForXVector

        self.features = AutoFeatureExtractor.from_pretrained(path)
        self.model = WavLMForXVector.from_pretrained(path).to(_device()).eval()

    @torch.inference_mode()
    def numbers(self, x, sr):
        x = resample(x, sr, 16000)[: 16000 * 15]
        batch = self.features(x, sampling_rate=16000, return_tensors="pt").to("cuda")
        e = self.model(**batch).embeddings[0].float().cpu().numpy()
        return e / np.linalg.norm(e)
