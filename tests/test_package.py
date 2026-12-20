import io
import json
from urllib.parse import parse_qs, urlparse
from unittest.mock import patch

from text_analysis_toolkit import analyze, MyMemoryTranslator

SV = "Kiruna ligger i norra Sverige och staden har genomgått stora förändringar under de senaste åren."
EN = "I love the beautiful buildings and the bright rooms in the new library."


def response(text):
    return io.BytesIO(json.dumps({"responseStatus": 200, "responseData": {"translatedText": text}}).encode())


def test_no_implicit_network_or_model():
    with patch("text_analysis_toolkit.mymemory.urlopen") as send:
        rows = analyze([SV, EN, "", SV], reviewed=[None, None, None, EN])
    send.assert_not_called()
    assert [r["analysis_status"] for r in rows] == ["english_required", "ready", "missing", "provided"]
    assert rows[-1]["compound"] == rows[1]["compound"] > 0
    assert rows[0]["compound"] is None


def test_explicit_mymemory_translation():
    with patch("text_analysis_toolkit.mymemory.urlopen", return_value=response(EN)) as send:
        rows = analyze([SV, EN, SV, ""], translator=MyMemoryTranslator())
    assert send.call_count == 1
    url = urlparse(send.call_args.args[0])
    assert url.netloc == "api.mymemory.translated.net" and url.path == "/get"
    assert parse_qs(url.query) == {"q": [SV], "langpair": ["sv|en"]}
    assert rows[0] == rows[2]
    assert rows[0]["analysis_status"] == "translated"
    assert rows[0]["text_for_vader"] == EN
    assert rows[0]["sentiment"] == "Positive"


def test_reject_repeated_input_errors_and_incomplete_output():
    for item in [response(SV), OSError(), io.BytesIO(b'{"quotaFinished":true}'), io.BytesIO(b'bad')]:
        with patch("text_analysis_toolkit.mymemory.urlopen", side_effect=[item]):
            row = analyze([SV], translator=MyMemoryTranslator())[0]
        assert row["compound"] is None and not row["text_for_vader"]
    with patch("text_analysis_toolkit.mymemory.urlopen", side_effect=[response(EN), OSError()]) as send:
        row = analyze(["我非常喜欢这个城市里的新图书馆。" * 30], translator=MyMemoryTranslator())[0]
    assert len(send.call_args_list) == 2 and row["compound"] is None
    for call in send.call_args_list:
        assert len(parse_qs(urlparse(call.args[0]).query)["q"][0].encode()) <= 500
