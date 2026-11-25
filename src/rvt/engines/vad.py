"""Voice-activity detection.

- ``SileroVAD``: the Silero VAD v5 ONNX model (MIT), run with onnxruntime
  directly (the ``silero-vad`` package would pull in PyTorch). 512-sample
  (32 ms) frames; robust to noise, which matters on phone audio. One ONNX
  session is shared; each VAD instance keeps its own recurrent state.
- ``WebRtcVAD``: Google's WebRTC VAD (GMM-based). No download, microseconds
  per frame, but fooled more easily by noise. 30 ms frames.
"""

from __future__ import annotations

import threading
import urllib.request
from pathlib import Path

import numpy as np

from ..audio import SAMPLE_RATE, pcm16_to_float
from ..retry import retry_sync

SILERO_URL = (
    "https://github.com/snakers4/silero-vad/raw/v5.1.2/src/silero_vad/data/"
    "silero_vad.onnx"
)
_SESSIONS: dict[str, object] = {}
_SESSIONS_LOCK = threading.Lock()


def download_silero(models_dir: Path) -> Path:
    path = Path(models_dir) / "silero_vad.onnx"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        retry_sync(
            lambda: urllib.request.urlretrieve(SILERO_URL, tmp),
            attempts=4,
            retry_on=(OSError,),
            what="silero download",
        )
        tmp.rename(path)
    return path


def _session(path: Path):
    import onnxruntime

    key = str(path)
    with _SESSIONS_LOCK:
        if key not in _SESSIONS:
            opts = onnxruntime.SessionOptions()
            # Tiny model: one thread each, so many sessions don't oversubscribe.
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            _SESSIONS[key] = onnxruntime.InferenceSession(
                key, sess_options=opts, providers=["CPUExecutionProvider"]
            )
        return _SESSIONS[key]


class SileroVAD:
    frame_samples = 512
    _CONTEXT = 64  # samples of the previous frame the v5 model expects

    def __init__(self, model_path: Path) -> None:
        self.session = _session(model_path)
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, self._CONTEXT), dtype=np.float32)
        self._sr = np.array(SAMPLE_RATE, dtype=np.int64)

    def speech_prob(self, frame: bytes) -> float:
        audio = pcm16_to_float(frame).reshape(1, -1)
        x = np.concatenate([self._context, audio], axis=1)
        out, self._state = self.session.run(
            None, {"input": x, "state": self._state, "sr": self._sr}
        )
        self._context = x[:, -self._CONTEXT :]
        return float(out[0][0])


class WebRtcVAD:
    frame_samples = 480  # 30 ms

    def __init__(self, aggressiveness: int = 2) -> None:
        import webrtcvad

        self._vad = webrtcvad.Vad(aggressiveness)

    def speech_prob(self, frame: bytes) -> float:
        return 1.0 if self._vad.is_speech(frame, SAMPLE_RATE) else 0.0
