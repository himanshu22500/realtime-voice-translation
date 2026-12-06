"""Engine adapters with the model libraries replaced by fakes (no downloads),
the stub engines, and the factory."""

from __future__ import annotations

import stat
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest
from helpers import FakeLLM, make_settings, pcm, silence, tone

from rvt.engines import factory, mt, stt, tts, vad
from rvt.engines.base import MTRequest
from rvt.engines.stub import EnergyVAD, StubMT, StubSTT, StubTTS, stub_engines
from rvt.llm import LLMResult


def fake_module(monkeypatch, name: str, **attrs) -> types.ModuleType:
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    monkeypatch.setitem(sys.modules, name, module)
    return module


# --- stubs -------------------------------------------------------------------------- #


def test_energy_vad():
    v = EnergyVAD()
    assert v.speech_prob(pcm(silence(0.02))) == 0.0
    assert v.speech_prob(pcm(tone(0.02, amp=0.3))) == 1.0
    mid = v.speech_prob(pcm(tone(0.02, amp=10 ** (-40 / 20) * np.sqrt(2))))
    assert 0.4 < mid < 0.6  # -40 dBFS is halfway between -50 and -30


def test_stub_stt_modes():
    audio = np.zeros(24000, dtype=np.float32)
    assert StubSTT().transcribe(audio, "en").text == "speech of 1.5 seconds"
    scripted = StubSTT(script=["a", "b"])
    assert [scripted.transcribe(audio, None).text for _ in range(3)] == ["a", "b", "a"]
    assert scripted.transcribe(audio, None).language == "en"
    assert StubSTT(fn=lambda a: f"n={len(a)}").transcribe(audio, "de").text == "n=24000"


def test_stub_mt_dictionary_and_placeholders():
    m = StubMT({"hello": "hola", "world": "mundo"})
    out = m.translate([MTRequest("Hello [T0], world!", "en", "es")])
    assert out == ["hola [T0], mundo!"]
    assert StubMT().translate([MTRequest("x 1.5", "en", "fr")]) == ["(fr) x 1.5"]
    assert m.batches == [1]


def test_stub_tts_chunks():
    chunks = list(StubTTS(sample_rate=22050).synthesize("hello", "es"))
    assert all(c.sample_rate == 22050 for c in chunks)
    total = sum(len(c.pcm) for c in chunks)
    assert total == int(0.3 * 22050) * 2
    assert max(len(c.pcm) for c in chunks) == 2205 * 2


def test_engines_warmup():
    engines = stub_engines()
    engines.warmup(("en", "de"))
    assert engines.stt.calls == 1 and engines.mt.batches == [1]


# --- STT ---------------------------------------------------------------------------- #


def _named_stt(name: str, text: str) -> StubSTT:
    engine = StubSTT(script=[text])
    engine.name = name
    return engine


def test_spillover_stt_routes_to_overflow_when_primary_is_busy():
    spill = stt.SpilloverSTT(_named_stt("gpu", "a"), _named_stt("cpu", "b"))
    audio = np.zeros(1600, dtype=np.float32)
    assert spill.name == "gpu+cpu"
    out = spill.transcribe(audio, "en")
    assert (out.text, out.engine) == ("a", "gpu")
    spill._primary_free.acquire()  # another worker is decoding on the primary
    try:
        out = spill.transcribe(audio, "en")
    finally:
        spill._primary_free.release()
    assert (out.text, out.engine) == ("b", "cpu")
    assert spill.transcribe(audio, "en").engine == "gpu"  # free again


def test_spillover_stt_parallel_decodes(monkeypatch):
    import threading

    started, release = threading.Event(), threading.Event()
    primary = _named_stt("gpu", "a")
    real = primary.transcribe

    def slow(audio, language):
        started.set()
        release.wait(5)
        return real(audio, language)

    monkeypatch.setattr(primary, "transcribe", slow)
    spill = stt.SpilloverSTT(primary, _named_stt("cpu", "b"))
    audio = np.zeros(1600, dtype=np.float32)
    results = []
    t = threading.Thread(target=lambda: results.append(spill.transcribe(audio, "en")))
    t.start()
    assert started.wait(5)
    assert spill.transcribe(audio, "en").engine == "cpu"  # didn't wait
    release.set()
    t.join(5)
    assert results[0].engine == "gpu"


def test_spillover_warmup_warms_both_engines():
    primary, overflow = _named_stt("gpu", "a"), _named_stt("cpu", "b")
    stub_engines(stt=stt.SpilloverSTT(primary, overflow)).warmup()
    assert primary.calls == 1 and overflow.calls == 1


def test_keep_filters_hallucinated_segments():
    assert stt._keep({"no_speech_prob": 0.1, "avg_logprob": -2.0})
    assert stt._keep({"no_speech_prob": 0.9, "avg_logprob": -0.2})
    assert not stt._keep({"no_speech_prob": 0.9, "avg_logprob": -1.5})


def test_mlx_whisper(monkeypatch):
    seen = {}

    def transcribe(audio, **kw):
        seen.update(kw, dtype=audio.dtype)
        return {
            "language": "es",
            "segments": [
                {"text": " Hola. ", "no_speech_prob": 0.1, "avg_logprob": -0.2},
                {"text": "Thanks", "no_speech_prob": 0.9, "avg_logprob": -2.0},
            ],
        }

    fake_module(monkeypatch, "mlx_whisper", transcribe=transcribe)
    engine = stt.MlxWhisperSTT("small")
    assert engine.repo == "mlx-community/whisper-small-mlx"
    out = engine.transcribe(np.zeros(16000, dtype=np.float64), None)
    assert (out.text, out.language) == ("Hola.", "es")
    assert seen["path_or_hf_repo"] == engine.repo and seen["dtype"] == np.float32
    assert stt.MlxWhisperSTT("org/custom").repo == "org/custom"


def test_faster_whisper(monkeypatch):
    made = []

    class WhisperModel:
        def __init__(self, name, **kw):
            made.append((name, kw))

        def transcribe(self, audio, **kw):
            segs = [
                SimpleNamespace(text=" one ", no_speech_prob=0.0, avg_logprob=-0.1),
                SimpleNamespace(text="junk", no_speech_prob=0.95, avg_logprob=-3.0),
                SimpleNamespace(text="two", no_speech_prob=0.0, avg_logprob=-0.1),
            ]
            return iter(segs), SimpleNamespace(language="en")

    fake_module(monkeypatch, "faster_whisper", WhisperModel=WhisperModel)
    engine = stt.FasterWhisperSTT("tiny", threads=2)
    assert engine.transcribe(np.zeros(160, dtype=np.float32), "en").text == "one two"
    engine.transcribe(np.zeros(160, dtype=np.float32), "en")
    assert len(made) == 1  # loaded once
    assert made[0][1]["compute_type"] == "int8" and made[0][1]["cpu_threads"] == 2


# --- MT ----------------------------------------------------------------------------- #


def test_default_device(monkeypatch):
    monkeypatch.setattr(mt.sys, "platform", "darwin")
    monkeypatch.setattr(mt.platform, "machine", lambda: "arm64")
    assert mt.default_device() == ("mps", "int8_float16")
    monkeypatch.setattr(mt.platform, "machine", lambda: "x86_64")
    assert mt.default_device() == ("cpu", "int8")


def test_nllb_translator(monkeypatch):
    calls = {}

    class SentencePieceProcessor:
        def __init__(self, model_file):
            calls["sp"] = model_file

        def encode(self, text, out_type):
            return text.split()

        def decode(self, tokens):
            return " ".join(tokens)

    class Translator:
        def __init__(self, path, **kw):
            calls["translator"] = (path, kw)

        def translate_batch(self, sources, **kw):
            calls["batch"] = (sources, kw)
            return [
                SimpleNamespace(hypotheses=[[kw["target_prefix"][i][0], *s[1:-1]]])
                for i, s in enumerate(sources)
            ]

    fake_module(monkeypatch, "ctranslate2", Translator=Translator)
    fake_module(
        monkeypatch, "sentencepiece", SentencePieceProcessor=SentencePieceProcessor
    )
    fake_module(monkeypatch, "huggingface_hub", snapshot_download=lambda repo: "/m")
    engine = mt.NllbTranslator("repo/x", device="cpu", compute_type="int8")
    assert engine.translate([]) == []
    out = engine.translate(
        [MTRequest("hello world", "en", "es"), MTRequest("guten tag", "de", "hi")]
    )
    assert out == ["hello world", "guten tag"]
    sources, kw = calls["batch"]
    assert sources[0] == ["eng_Latn", "hello", "world", "</s>"]
    assert kw["target_prefix"] == [["spa_Latn"], ["hin_Deva"]]
    assert kw["max_decoding_length"] == 2 * 4 + 16
    assert calls["sp"] == "/m/sentencepiece.bpe.model"
    assert calls["translator"][1]["device"] == "cpu"
    engine.translate([MTRequest("again", "en", "es")])  # loaded once


def test_llm_translator():
    llm = FakeLLM(LLMResult(text="", structured={"translations": [" uno ", "dos"]}))
    engine = mt.LLMTranslator(llm)
    assert engine.translate([]) == []
    reqs = [
        MTRequest("one", "en", "es", {"one": "uno"}),
        MTRequest("two", "en", "es"),
    ]
    assert engine.translate(reqs) == ["uno", "dos"]
    prompt = llm.calls[0]["prompt"]
    assert '1. [English → Spanish; glossary: "one" → "uno"] one' in prompt
    assert "2. [English → Spanish] two" in prompt
    with pytest.raises(RuntimeError, match="returned 2 translations for 1"):
        engine.translate(reqs[:1])


# --- TTS ---------------------------------------------------------------------------- #


def test_piper_voice_files():
    assert tts.piper_voice_files("es_ES-davefx-medium") == (
        "es/es_ES/davefx/medium/es_ES-davefx-medium.onnx",
        "es/es_ES/davefx/medium/es_ES-davefx-medium.onnx.json",
    )


def test_piper_tts(monkeypatch):
    downloads = []

    def hf_hub_download(repo, path):
        downloads.append(path)
        return f"/cache/{path}"

    class PiperVoice:
        loaded = []

        @classmethod
        def load(cls, path):
            cls.loaded.append(path)
            return cls()

        def synthesize(self, text):
            yield SimpleNamespace(audio_int16_bytes=b"\1\0" * 3000, sample_rate=22050)

    fake_module(monkeypatch, "huggingface_hub", hf_hub_download=hf_hub_download)
    fake_module(monkeypatch, "piper", PiperVoice=PiperVoice)
    engine = tts.PiperTTS()
    chunks = list(engine.synthesize("Hola.", "es"))
    assert [len(c.pcm) for c in chunks] == [4410, 1590]
    assert chunks[0].sample_rate == 22050
    list(engine.synthesize("Otra.", "es"))
    assert PiperVoice.loaded == [
        "/cache/es/es_ES/davefx/medium/es_ES-davefx-medium.onnx"
    ]
    assert engine.has_voice("es")
    assert not engine.has_voice("xx")


def test_piper_cache_lookup(monkeypatch):
    cached = {
        "en/en_US/lessac/medium/en_US-lessac-medium.onnx",
        "en/en_US/lessac/medium/en_US-lessac-medium.onnx.json",
    }

    def try_to_load_from_cache(repo, path):
        return f"/c/{path}" if path in cached else None

    fake_module(
        monkeypatch, "huggingface_hub", try_to_load_from_cache=try_to_load_from_cache
    )
    engine = tts.PiperTTS(download=False)
    assert engine.has_voice("en")
    assert not engine.has_voice("de")
    fake_module(monkeypatch, "piper", PiperVoice=object)
    with pytest.raises(FileNotFoundError, match="not downloaded"):
        list(engine.synthesize("Hallo.", "de"))


def test_piper_cache_without_hub(monkeypatch):
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    assert tts._cached_piper_voice("en_US-lessac-medium") is None


FAKE_SAY = """\
#!{python}
import sys, wave
args = sys.argv[1:]
path = args[args.index("-o") + 1]
rate = int(args[-1].split("@")[1])
text = sys.stdin.read()
with open(path + ".args", "w") as f:
    f.write(" ".join(args) + "|" + text)
with wave.open(path, "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate)
    w.writeframes(b"\\x10\\x00" * (rate // 10))
"""


@pytest.fixture
def fake_say(tmp_path):
    path = tmp_path / "say"
    path.write_text(FAKE_SAY.format(python=sys.executable))
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


def test_say_tts(fake_say):
    engine = tts.SayTTS(binary=fake_say)
    audio, rate = engine.render("Hola", "es", sample_rate=16000)
    assert rate == 16000 and len(audio) == 1600
    chunks = list(engine.synthesize("Hola", "es"))
    assert {c.sample_rate for c in chunks} == {22050}
    assert sum(len(c.pcm) for c in chunks) == 2205 * 2
    assert isinstance(tts.SayTTS.available(), bool)


def test_auto_tts_falls_back_to_say(monkeypatch, fake_say):
    fake_module(
        monkeypatch, "huggingface_hub", try_to_load_from_cache=lambda r, p: None
    )
    engine = tts.AutoTTS()
    engine.say.binary = fake_say
    chunks = list(engine.synthesize("Hola", "es"))
    assert chunks and chunks[0].sample_rate == 22050


# --- VAD ---------------------------------------------------------------------------- #


def test_webrtc_vad():
    v = vad.WebRtcVAD(3)
    assert v.speech_prob(pcm(silence(0.03))) == 0.0
    assert v.frame_samples == 480


def test_silero_vad_with_fake_onnxruntime(monkeypatch, tmp_path):
    class Session:
        def __init__(self, path, sess_options=None, providers=None):
            self.path = path

        def run(self, _, inputs):
            assert inputs["input"].shape == (1, 512 + 64)
            assert inputs["sr"] == 16000
            return np.array([[0.8]], dtype=np.float32), inputs["state"]

    class SessionOptions:
        pass

    fake_module(
        monkeypatch,
        "onnxruntime",
        InferenceSession=Session,
        SessionOptions=SessionOptions,
    )
    monkeypatch.setattr(vad, "_SESSIONS", {})
    model = tmp_path / "silero_vad.onnx"
    model.write_bytes(b"onnx")
    assert vad.download_silero(tmp_path) == model  # already there: no download
    v = vad.SileroVAD(model)
    assert v.speech_prob(pcm(tone(512 / 16000))) == pytest.approx(0.8)
    assert vad.SileroVAD(model).session is v.session  # one session shared


def test_download_silero(monkeypatch, tmp_path):
    def fake_retrieve(url, dest):
        assert url == vad.SILERO_URL
        dest.write_bytes(b"model")

    monkeypatch.setattr(vad.urllib.request, "urlretrieve", fake_retrieve)
    path = vad.download_silero(tmp_path / "models")
    assert path.read_bytes() == b"model"


# --- factory ------------------------------------------------------------------------ #


def test_factory_stub_engines():
    s = make_settings()
    engines = factory.build_engines(s)
    assert isinstance(engines.new_vad(), EnergyVAD)
    assert isinstance(engines.stt, StubSTT)
    assert isinstance(engines.mt, StubMT)
    assert isinstance(engines.tts, StubTTS)


def test_factory_real_engine_choices_construct_lazily(monkeypatch):
    # Constructors don't import the model libraries, so this runs offline.
    s = make_settings(
        vad_engine="webrtc",
        stt_engine="faster-whisper",
        mt_engine="nllb",
        tts_engine="piper",
    )
    assert isinstance(factory.make_vad_factory(s)(), vad.WebRtcVAD)
    assert isinstance(factory.make_stt(s), stt.FasterWhisperSTT)
    assert isinstance(factory.make_mt(s), mt.NllbTranslator)
    assert isinstance(factory.make_tts(s), tts.PiperTTS)
    assert isinstance(
        factory.make_stt(make_settings(stt_engine="mlx")), stt.MlxWhisperSTT
    )
    spill = factory.make_stt(
        make_settings(stt_engine="mlx", stt_spillover="faster-whisper")
    )
    assert isinstance(spill, stt.SpilloverSTT)
    assert spill.name == "mlx-whisper+faster-whisper"
    assert spill.overflow.threads == 4
    assert isinstance(factory.make_tts(make_settings(tts_engine="say")), tts.SayTTS)
    assert isinstance(factory.make_tts(make_settings(tts_engine="auto")), tts.AutoTTS)


def test_factory_silero(monkeypatch, tmp_path):
    monkeypatch.setattr(vad, "download_silero", lambda d: tmp_path / "m.onnx")
    made = factory.make_vad_factory(make_settings(vad_engine="silero"))
    assert made.func is vad.SileroVAD and made.args == (tmp_path / "m.onnx",)


def test_factory_llm_mt():
    llm = FakeLLM(LLMResult(text=""))
    engine = factory.make_mt(make_settings(mt_engine="llm"), llm)
    assert isinstance(engine, mt.LLMTranslator) and engine.provider is llm
    built = factory.make_mt(make_settings(mt_engine="llm"))
    assert built.provider.model == "claude-opus-5-5"


@pytest.mark.parametrize(
    ("fn", "field"),
    [
        (factory.make_vad_factory, "vad_engine"),
        (factory.make_stt, "stt_engine"),
        (factory.make_mt, "mt_engine"),
        (factory.make_tts, "tts_engine"),
    ],
)
def test_factory_unknown_engine(fn, field):
    s = make_settings()
    object.__setattr__(s, field, "bogus")  # bypass validation
    with pytest.raises(ValueError, match="unknown RVT_"):
        fn(s)
