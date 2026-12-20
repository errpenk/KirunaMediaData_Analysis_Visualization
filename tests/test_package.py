from types import SimpleNamespace
from unittest.mock import patch

from text_analysis_toolkit import OfflineTranslator, analyze, analyze_batches

SV = "Kiruna ligger i norra Sverige och staden har genomgått stora förändringar under de senaste åren."
EN = "I love the beautiful buildings and the bright rooms in the new library."


def test_local_input_without_model():
    with patch("socket.socket.connect", side_effect=AssertionError):
        rows = analyze([SV, EN, "", SV], reviewed=[None, None, None, EN])
    assert [r["analysis_status"] for r in rows] == ["english_required", "ready", "missing", "provided"]
    assert rows[-1]["compound"] == rows[1]["compound"] > 0
    assert rows[0]["compound"] is None


def test_local_batches_deduplicate_and_restore_alignment():
    engine = OfflineTranslator.__new__(OfflineTranslator)
    engine.tags = {"__sv__"}
    engine.tokenizer = SimpleNamespace(encode=lambda text, out_type: [text], decode=lambda tokens: tokens[0])
    calls = []

    def translate(sources, **options):
        calls.append(len(sources))
        return [SimpleNamespace(hypotheses=[["__en__", EN, "</s>"]]) for _ in sources]

    engine.model = SimpleNamespace(translate_batch=translate)
    inputs = [SV + f" {i}" for i in range(10)]
    with patch("socket.socket.connect", side_effect=AssertionError):
        batches = list(analyze_batches(inputs + [inputs[0], EN, ""], translator=engine))
    assert calls == [8, 2]
    assert batches[:-1] == [None, None]
    rows = batches[-1]
    assert rows[0] == rows[10]
    assert rows[0]["translation"] == EN
    assert rows[0]["sentiment"] == "Positive"
    assert rows[-1]["compound"] is None and rows[-2]["analysis_status"] == "ready"


def test_reject_unchanged_translation():
    translator = SimpleNamespace(translate=lambda text, language: text)
    row = analyze([SV], translator=translator)[0]
    assert row["analysis_status"] == "translation_unverified"
    assert not row["text_for_vader"] and row["compound"] is None
