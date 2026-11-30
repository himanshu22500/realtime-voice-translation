"""The accuracy eval, offline: no network, no models, no real claude."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pytest

from rvt import glossary as gl
from rvt.client import SessionResult, UtteranceResult
from rvt.engines.base import MTRequest
from rvt.evaluation import audio_gen, flores, glossary_eval, judge, metrics, run
from rvt.llm import LLMError, LLMResult

# --- FLORES ------------------------------------------------------------------------- #

LINES = {
    "eng_Latn": [f"English sentence {i}." for i in range(30)],
    "spa_Latn": [f"Frase en español {i}." for i in range(30)],
    "deu_Latn": [f"Deutscher Satz {i}." for i in range(30)],
}


def _fake_tarball() -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for code, lines in LINES.items():
            data = ("\n".join(lines) + "\n").encode()
            info = tarfile.TarInfo(f"./flores200_dataset/devtest/{code}.devtest")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def test_flores_download_extract_and_load(tmp_path: Path) -> None:
    calls = []

    def download(url: str, dest: Path) -> None:
        calls.append(url)
        if len(calls) == 1:
            raise OSError("flaky network")  # retried
        dest.write_bytes(_fake_tarball())

    root = flores.ensure_flores(tmp_path, download=download)
    assert len(calls) == 2
    assert flores.load_split(root, "spa_Latn")[3] == "Frase en español 3."
    assert len(flores.load_split(root, "eng_Latn")) == 30
    # Second call: already there, no download.
    assert flores.ensure_flores(tmp_path, download=download) == root
    assert len(calls) == 2
    with pytest.raises(FileNotFoundError):
        flores.load_split(root, "hin_Deva")


def test_subset_is_deterministic_and_shared() -> None:
    a = flores.select_ids(1012, 150, seed=0)
    assert a == flores.select_ids(1012, 150, seed=0)
    assert a == sorted(a) and len(set(a)) == 150
    assert a != flores.select_ids(1012, 150, seed=1)
    assert flores.select_ids(10, 50, seed=0) == list(range(10))


# --- metrics ------------------------------------------------------------------------ #


def test_normalize_and_wer() -> None:
    assert metrics.normalize("Hello, World!  It's  me.") == "hello world it s me"
    assert metrics.normalize("नमस्ते, दुनिया।") == "नमस्ते दुनिया"
    assert metrics.word_edits("the cat sat", "The cat sat.") == (0, 3)
    assert metrics.word_edits("the cat sat", "the dog sat down") == (2, 3)
    assert metrics.word_edits("a b c", "") == (3, 3)
    assert metrics.wer(["a b c d", "x y"], ["a b c d", "x"]) == pytest.approx(1 / 6)
    assert metrics.wer([], []) == 0.0


def test_chrf_and_bleu() -> None:
    refs = ["the cat sat on the mat", "it is raining today"]
    perfect = metrics.corpus_scores(refs, refs, "es")
    assert perfect.chrf == pytest.approx(100.0)
    assert perfect.bleu == pytest.approx(100.0)
    assert perfect.bleu_tokenize == "13a"
    worse = metrics.corpus_scores(["the dog sat", ""], refs, "es")
    assert worse.chrf < 60 and worse.bleu < perfect.bleu
    assert metrics.sentence_chrf("the cat sat on the mat", refs[0]) == 100.0
    assert metrics.sentence_chrf("", refs[0]) == 0.0


def test_bleu_tokenizer_choice() -> None:
    assert metrics.bleu_tokenizer("de") == "13a"
    assert metrics.bleu_tokenizer("hi") in ("flores200", "13a")


# --- judge -------------------------------------------------------------------------- #


class FakeJudgeProvider:
    model = "fake-judge"

    def __init__(self, fail_first: int = 0, skip_one: bool = False) -> None:
        self.prompts: list[str] = []
        self.fail_first = fail_first
        self.skip_one = skip_one

    async def complete(self, prompt, *, system, json_schema=None):
        self.prompts.append(prompt)
        if len(self.prompts) <= self.fail_first:
            raise LLMError("claude timed out")
        items = json.loads(prompt[prompt.index("[") :])
        scores = [
            {
                "id": it["id"],
                "score": 100 if it["hypothesis"] == it["reference"] else 40,
            }
            for it in items
        ]
        if self.skip_one and len(self.prompts) == 1:
            scores = scores[1:]
        return LLMResult(text="", structured={"scores": scores}, cost_usd=0.01)


def _items(n: int) -> list[judge.JudgeItem]:
    return [
        judge.JudgeItem(
            str(i), f"src {i}", f"ref {i}", f"ref {i}" if i % 2 else f"hyp {i}"
        )
        for i in range(n)
    ]


async def test_judge_batches_and_caches(tmp_path: Path) -> None:
    provider = FakeJudgeProvider()
    cache = judge.JudgeCache(tmp_path / "cache.jsonl")
    j = judge.Judge(provider, cache, batch_size=20, backoff_base=0.0)
    items = _items(45) + [judge.JudgeItem("empty", "src", "ref", "  ")]
    scores = await j.score(items, "en", "es")
    assert len(provider.prompts) == 3  # 45 items in batches of 20
    assert scores["1"] == 100 and scores["2"] == 40
    assert scores["empty"] == 0  # no call for an empty output
    assert j.cost_usd == pytest.approx(0.03)
    # A rerun (new cache object, same file) makes no calls.
    provider2 = FakeJudgeProvider()
    j2 = judge.Judge(provider2, judge.JudgeCache(tmp_path / "cache.jsonl"))
    assert await j2.score(items, "en", "es") == scores
    assert provider2.prompts == []


async def test_judge_retries_and_rejects_incomplete(tmp_path: Path) -> None:
    provider = FakeJudgeProvider(fail_first=1, skip_one=False)
    j = judge.Judge(provider, judge.JudgeCache(tmp_path / "c.jsonl"), backoff_base=0.0)
    scores = await j.score(_items(3), "en", "de")
    assert len(provider.prompts) == 2 and None not in scores.values()

    # A batch that skips an item is retried; persistent failure → None.
    class Broken(FakeJudgeProvider):
        async def complete(self, prompt, *, system, json_schema=None):
            self.prompts.append(prompt)
            return LLMResult(text="", structured={"scores": []})

    broken = Broken()
    j = judge.Judge(
        broken, judge.JudgeCache(tmp_path / "d.jsonl"), attempts=2, backoff_base=0.0
    )
    scores = await j.score(_items(2), "en", "de")
    assert scores == {"0": None, "1": None}
    assert len(broken.prompts) == 2 and j.failed_batches == 1


def test_parse_scores_validates() -> None:
    assert judge.parse_scores({"scores": [{"id": "1", "score": 90}]}, ["1"]) == {
        "1": 90
    }
    with pytest.raises(judge.BadJudgement):
        judge.parse_scores({"scores": [{"id": "1", "score": 190}]}, ["1"])
    with pytest.raises(judge.BadJudgement):
        judge.parse_scores(None, ["1"])


# --- audio -------------------------------------------------------------------------- #


def test_audio_cache_and_phone(tmp_path: Path) -> None:
    rendered = []

    def render(text: str, language: str, rate: int):
        rendered.append(text)
        t = np.arange(int(0.5 * 22050)) / 22050
        return (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), 22050

    texts = {3: "three", 7: "seven"}
    clean = audio_gen.ensure_audio(texts, "en", directory=tmp_path, render=render)
    assert clean[3] == tmp_path / "en" / "3.wav" and clean[3].exists()
    phone = audio_gen.ensure_audio(
        texts, "en", "phone", directory=tmp_path, render=render
    )
    assert phone[7] == tmp_path / "en-phone" / "7.wav"
    assert sorted(rendered) == ["seven", "three"]  # phone reuses the clean file
    audio = run.load_utterance(phone[7])
    assert len(audio) == int((run.LEAD_SILENCE_S + 0.5) * 16000)
    with pytest.raises(ValueError):
        audio_gen.ensure_audio(texts, "en", "radio", directory=tmp_path)


# --- the run ------------------------------------------------------------------------ #


class UpperMT:
    """A stand-in translator: the text upper-cased, tagged with the target."""

    name = "upper"
    native_glossary = False

    def __init__(self) -> None:
        self.batches: list[int] = []

    def translate(self, requests: list[MTRequest]) -> list[str]:
        self.batches.append(len(requests))
        return [f"{r.target_lang}:{r.text.upper()}" for r in requests]


def test_translate_texts_splits_like_the_server() -> None:
    mt = UpperMT()
    out = run.translate_texts(
        mt, ["One two three. Four five six.", "Seven eight nine."], "en", "es"
    )
    assert out == ["es:ONE TWO THREE. es:FOUR FIVE SIX.", "es:SEVEN EIGHT NINE."]
    assert mt.batches == [3]


def test_parse_pairs() -> None:
    assert run.parse_pairs("en-es, es-en") == [("en", "es"), ("es", "en")]
    with pytest.raises(ValueError):
        run.parse_pairs("en")
    with pytest.raises(ValueError):
        run.parse_pairs("en-xx")


async def test_run_flores_end_to_end(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "flores").mkdir()
    (tmp_path / "flores" / "flores200_dataset.tar.gz").write_bytes(_fake_tarball())
    sessions: list[dict] = []

    async def fake_session(url, utterances, *, source_lang, target_lang, **kw):
        refs = kw["references"]
        sessions.append({"n": len(utterances), "pair": (source_lang, target_lang)})
        res = SessionResult(session_id="s")
        for i, ref in enumerate(refs):
            utt = UtteranceResult(index=i, reference=ref)
            if "1" in ref:  # some turns get dropped
                utt.dropped, utt.completed = ["no speech recognised"], False
            else:
                utt.transcript, utt.translation = "english sentence", ref
                utt.completed, utt.turns = True, [i]
            res.utterances.append(utt)
        return res

    monkeypatch.setattr(run, "run_session", fake_session)

    def render(text, language, rate):
        return np.zeros(1600, dtype=np.float32), 16000

    cfg = run.FloresConfig(
        pairs=[("en", "es"), ("en", "de")],
        name="t",
        n=12,
        seed=0,
        conditions=["clean", "phone"],
        phone_pairs=[("en", "es")],
        sessions=4,
        round_size=8,
        flores_dir=tmp_path / "flores",
        audio_dir=tmp_path / "audio",
        runs_dir=tmp_path / "runs",
        results_dir=tmp_path / "results",
    )
    provider = FakeJudgeProvider()
    j = judge.Judge(provider, judge.JudgeCache(tmp_path / "jc.jsonl"))
    mt = UpperMT()
    path, payload = await run.run_flores(
        cfg,
        judge=j,
        make_translator=lambda: mt,
        render=render,
        server_info=lambda url: {"ready": True},
    )
    assert path == tmp_path / "results" / "eval-t.json"
    saved = json.loads(path.read_text())
    assert saved["meta"]["dataset"]["licence"] == "CC-BY-SA-4.0"
    assert len(saved["meta"]["sentence_ids"]) == 12
    m = saved["metrics"]
    assert set(m) == {"en-es", "en-de"}
    assert set(m["en-es"]) == {"clean", "phone"} and set(m["en-de"]) == {"clean"}
    es = m["en-es"]["clean"]
    ids = saved["meta"]["sentence_ids"]
    dropped = sum(1 for i in ids if "1" in str(i))
    assert es["n"] == 12 and es["completed"] == 12 - dropped
    assert es["dropped_turns"] == dropped
    assert 0 < es["chrf"] < 100 and es["text_only_chrf"] < es["chrf"]
    assert es["judge_n"] == 12 and es["text_only_judge_n"] == 12
    assert es["bleu_tokenize"] == "13a"
    # 12 sentences, rounds of 8 over 4 sessions → slices of 2 then 1.
    assert sorted(s["n"] for s in sessions[:4]) == [2, 2, 2, 2]
    assert (tmp_path / "audio" / "en-phone").is_dir()
    rows = (tmp_path / "runs" / "t" / "en-es-clean.jsonl").read_text().splitlines()
    assert len(rows) == 12 and "judge" in json.loads(rows[0])

    # Resume: everything is cached, so no sessions, no MT and no judge calls.
    before, calls = len(sessions), len(provider.prompts)
    mt.batches.clear()
    await run.run_flores(
        cfg,
        judge=j,
        make_translator=lambda: mt,
        render=render,
        server_info=lambda url: {},
    )
    assert len(sessions) == before and mt.batches == []
    assert len(provider.prompts) == calls


def test_score_condition_counts_missing_rows() -> None:
    text_rows = {
        i: {"source": "a b", "reference": "x y", "translation": "x y"} for i in (1, 2)
    }
    loop_rows = {1: {"transcript": "a b", "translation": "x y", "completed": True}}
    m = run.score_condition(("en", "es"), [1, 2], loop_rows, text_rows, None, None)
    assert m["completion_rate"] == 0.5 and m["wer"] == 0.5
    assert m["text_only_chrf"] == pytest.approx(100.0) and m["chrf"] < 100
    assert "judge_mean" not in m


# --- glossary ----------------------------------------------------------------------- #


def test_glossary_set_is_consistent() -> None:
    items = glossary_eval.load_items()
    assert len(items) >= 40
    assert len({it.id for it in items}) == len(items)
    seen: dict[str, dict[str, str]] = {}
    for it in items:
        assert 1 <= len(it.terms) <= 2
        for term, translations in it.terms.items():
            assert set(translations) == {"es", "de", "hi"}
            assert seen.setdefault(term, translations) == translations
        for lang in ("es", "de", "hi"):
            # Every declared term is found in its own sentence.
            found = gl.matching_terms(it.text, glossary_eval.glossary_for(items, lang))
            assert set(it.terms) <= set(found), it.id


class DictMT:
    """Keeps placeholders except in sentences that mention 'tablet', where it
    loses them (forcing the inline retry); never uses glossary words itself."""

    name = "dict"
    native_glossary = False

    def translate(self, requests: list[MTRequest]) -> list[str]:
        out = []
        for r in requests:
            text = r.text
            if "twice" in text:
                text = text.replace("[T0]", "pill").replace("comprimido", "pill")
            out.append(text)
        return out


class FakeRepair:
    model = "fake-repair"

    def __init__(self) -> None:
        self.calls = 0

    async def complete(self, prompt, *, system, json_schema=None):
        self.calls += 1
        draft = prompt.split("Draft translation")[1].split(": ", 1)[1].split("\n")[0]
        required = prompt.split('" → "')[1].split('"')[0]
        return LLMResult(text="", structured={"translation": f"{draft} {required}"})


async def test_run_glossary(tmp_path: Path) -> None:
    data = tmp_path / "g.jsonl"
    rows = [
        {
            "id": "a",
            "domain": "medical",
            "text": "Take one tablet twice a day.",
            "terms": {"tablet": {"es": "comprimido"}},
        },
        {
            "id": "b",
            "domain": "tech",
            "text": "The firewall blocked it.",
            "terms": {"firewall": {"es": "cortafuegos"}},
        },
    ]
    data.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    llm = FakeRepair()
    path, payload = await glossary_eval.run_glossary(
        ["es"],
        name="g",
        make_translator=DictMT,
        llm=llm,
        data=data,
        runs_dir=tmp_path / "runs",
        results_dir=tmp_path / "results",
    )
    m = payload["metrics"]["en-es"]
    assert m["terms_expected"] == 2
    assert m["no_enforcement"] == {"present": 0, "adherence": 0.0}
    # "firewall" survives as a placeholder; "tablet" is lost twice.
    assert m["placeholders"]["present"] == 1
    assert m["placeholders"]["inline_retries"] == 1
    assert m["llm_repair"] == {
        "present": 2,
        "adherence": 1.0,
        "repair_calls": 1,
        "repaired_terms": 1,
    }
    assert path == tmp_path / "results" / "glossary-g.json"
    out = (tmp_path / "runs" / "g" / "glossary-en-es.jsonl").read_text().splitlines()
    assert json.loads(out[0])["inline_retry"] is True


def test_smaller_subsets_are_nested() -> None:
    small, large = flores.select_ids(1012, 100, 0), flores.select_ids(1012, 150, 0)
    assert set(small) <= set(large)


def test_parse_scale() -> None:
    assert run.parse_scale("en-es:clean=100, en-es:phone=50") == {
        "en-es:clean": 100,
        "en-es:phone": 50,
    }
    with pytest.raises(ValueError):
        run.parse_scale("en-es=100")


async def test_judge_budget_and_cache_only(tmp_path: Path) -> None:
    provider = FakeJudgeProvider()
    j = judge.Judge(
        provider, judge.JudgeCache(tmp_path / "c.jsonl"), batch_size=2, max_calls=1
    )
    scores = await j.score(_items(4), "en", "es")
    assert len(provider.prompts) == 1 and j.calls == 1
    assert sum(v is None for v in scores.values()) == 2  # second batch: no budget
    again = await j.score(_items(4), "en", "es", cache_only=True)
    assert again == scores and len(provider.prompts) == 1


async def test_run_flores_scale_and_judge_subset(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "flores").mkdir()
    (tmp_path / "flores" / "flores200_dataset.tar.gz").write_bytes(_fake_tarball())

    async def fake_session(url, utterances, *, source_lang, target_lang, **kw):
        res = SessionResult(session_id="s")
        for i, ref in enumerate(kw["references"]):
            utt = UtteranceResult(index=i, reference=ref, turns=[i], completed=True)
            utt.transcript, utt.translation = "english sentence", ref
            res.utterances.append(utt)
        return res

    monkeypatch.setattr(run, "run_session", fake_session)
    cfg = run.FloresConfig(
        pairs=[("en", "es"), ("en", "de")],
        name="s",
        n=12,
        conditions=["clean", "phone"],
        phone_pairs=[("en", "es")],
        scale={"en-es:phone": 6, "en-de:clean": 8},
        judge_n={"en-es:clean": 4},
        judge_text_cached_only=True,
        flores_dir=tmp_path / "flores",
        audio_dir=tmp_path / "audio",
        runs_dir=tmp_path / "runs",
        results_dir=tmp_path / "results",
    )
    provider = FakeJudgeProvider()
    j = judge.Judge(provider, judge.JudgeCache(tmp_path / "jc.jsonl"))
    _, payload = await run.run_flores(
        cfg,
        judge=j,
        make_translator=UpperMT,
        render=lambda text, lang, rate: (np.zeros(1600, dtype=np.float32), 16000),
        server_info=lambda url: {},
    )
    scale = payload["meta"]["scale"]
    assert scale["en-es"] == {
        "clean": {"n": 12, "judged": 4},
        "phone": {"n": 6, "judged": 0},
    }
    assert scale["en-de"] == {"clean": {"n": 8, "judged": 0}}
    es = payload["metrics"]["en-es"]
    assert es["clean"]["judge_n"] == 4 and len(provider.prompts) == 1
    # Text-only judged from the cache only: nothing cached → no scores.
    assert es["clean"]["text_only_judge_n"] == 0
    assert "judge_mean" not in es["phone"]
    assert es["phone"]["clean_same_ids"]["n"] == 6
    assert payload["metrics"]["en-de"]["clean"]["n"] == 8
    phone_ids = flores.select_ids(30, 6, 0)
    assert set(phone_ids) <= set(payload["meta"]["sentence_ids"])
