"""Regression checks use synthetic data and mocked providers; no paid API or model download."""
import importlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from Hybrid.classifier import config, semantic_classifier, llm_classifier
from Hybrid.classifier.pipeline import run
from Hybrid.classifier.cleaner import _apply_filters
from VADER.VADER_Script.sentiment import run_vader, classify
from VADER.VADER_Script import translator
from VADER_sentiment_analysis_script import analyze_file
from LanDect.detector import detect_languages_in_file

ROOT = Path(__file__).resolve().parents[1]


def settings(**overrides):
    values = {key: value for key, value in vars(config).items() if key.isupper()}
    values.update(overrides)
    return SimpleNamespace(**values)


def local_module(monkeypatch, folder, module):
    monkeypatch.syspath_prepend(str(ROOT / folder))
    for name in ['config', 'Keywords', 'Classifier', 'PostConfig', 'reply_classifier', 'reply_keywords', 'reply_pipeline', 'Pipeline']:
        monkeypatch.delitem(sys.modules, name, raising=False)
    return importlib.import_module(module)


@pytest.mark.parametrize('script', [
    'Dict/X/Post/Main.py', 'Dict/X/Reply/Main.py', 'Dict/Raddit/Reply/main.py',
    'LanDect/detector.py', 'LanDect/LanBatch.py', 'LanDect/LanBatchFull.py',
    'VADER_sentiment_analysis_script.py',
])
def test_entrypoint_help(script):
    result = subprocess.run([sys.executable, str(ROOT / script), '--help'], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert 'usage:' in result.stdout


@pytest.mark.parametrize('folder,module,column', [
    ('Dict/X/Post', 'Pipeline', 'Title/Description'),
    ('Dict/X/Reply', 'reply_pipeline', 'Title/Description'),
    ('Dict/Raddit/Reply', 'reply_pipeline', 'CONTENT'),
])
@pytest.mark.parametrize('empty', [False, True])
def test_dictionary_pipelines_preserve_all_rows(monkeypatch, tmp_path, folder, module, column, empty):
    pipeline = local_module(monkeypatch, folder, module)
    df = pd.DataFrame({'id': [] if empty else [1, 2, 3, 4], column: [] if empty else ['Kiruna church relocation', 'LKAB iron ore mining', None, 'cats and dogs']})
    groups = pipeline.run_pipeline(df)
    assert sum(map(len, groups)) == len(df)
    assert sorted(pd.concat(groups)['id'].tolist()) == df['id'].tolist()
    pipeline.print_report(df, *groups)
    if len(groups) == 3:
        for index, group in enumerate(groups):
            target = tmp_path / f'{index}.xlsx'
            pipeline.save_data(group, target)
            assert len(pd.read_excel(target)) == len(group)
    elif folder.endswith('Raddit/Reply'):
        target = tmp_path / 'replies.xlsx'
        pipeline.save_data(*groups, target)
        book = pd.read_excel(target, sheet_name=None)
        assert sum(map(len, book.values())) == len(df)


def test_reddit_post_entrypoint_and_context(tmp_path, monkeypatch):
    df = pd.DataFrame({'id': [1, 2, 3, 4], 'Title': ['Kiruna and Stockholm', 'Stockholm and Kiruna', 'Norrbotten mining', None]})
    df.to_excel(tmp_path / 'post_data.xlsx', sheet_name='post data', index=False)
    result = subprocess.run([sys.executable, str(ROOT / 'Dict/Raddit/Main.py')], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    output = pd.read_excel(tmp_path / 'post_data_cleaned.xlsx', sheet_name='All Posts')
    assert output['Cleaned_Category'].tolist() == [1, 1, 2, 0]
    classifier = local_module(monkeypatch, 'Dict/Raddit', 'Classifier')
    assert classifier.classify_post(None, 'Kiruna relocation')[0] == 1


def test_language_detection_parallel_matches_serial(tmp_path):
    source = tmp_path / 'data.CSV'
    pd.DataFrame({'CONTENT': ['This is a longer English sentence about the city and its people.', None]}).to_csv(source, index=False)
    first = detect_languages_in_file(source, 'CONTENT')
    second = detect_languages_in_file(source, 'CONTENT', workers=4)
    assert first['detected_lang'].tolist() == second['detected_lang'].tolist() == ['en', 'unknown']
    with pytest.raises(ValueError, match='positive'):
        detect_languages_in_file(source, 'CONTENT', batch_size=0)


@pytest.mark.parametrize('value', [None, float('nan'), pd.NA])
def test_missing_vader_scores_are_not_neutral(value):
    assert classify(value) == 'N/A'
    output = run_vader(pd.DataFrame({'text_for_vader': ['I love this!', '', value, 'I hate this.']}))
    assert output['sentiment_label'].tolist() == ['Positive', 'N/A', 'N/A', 'Negative']


def test_sentiment_file_round_trip_and_empty(tmp_path):
    for texts in [['I love this!', '', None], []]:
        source, target = tmp_path / 'source.csv', tmp_path / 'result.xlsx'
        pd.DataFrame({'CONTENT': texts}).to_csv(source, index=False)
        result = analyze_file(source, target)
        assert len(pd.read_excel(target)) == len(texts)
        assert result['sentiment'].tolist() == (['Positive', 'Unknown', 'Unknown'] if texts else [])
    with pytest.raises(ValueError, match='different'):
        analyze_file(source, source)


def test_translation_failure_keeps_original_and_missing_score(monkeypatch):
    monkeypatch.setattr(translator, 'detect_language', lambda text: 'sv')
    monkeypatch.setattr(translator.config, 'MAX_RETRIES', 1)
    monkeypatch.setattr(translator.time, 'sleep', lambda delay: None)
    class FailedTranslator:
        def __init__(self, **kwargs):
            pass
        def translate(self, text):
            raise RuntimeError('Test provider failure')
    monkeypatch.setattr(translator, 'GoogleTranslator', FailedTranslator)
    output = run_vader(translator.detect_and_translate(pd.DataFrame({'CONTENT': ['Svensk text']}), 'CONTENT'))
    assert output['CONTENT'].tolist() == ['Svensk text']
    assert output['translation_status'].tolist() == ['failed']
    assert output['sentiment_label'].tolist() == ['N/A']


def test_llm_response_validation_and_failure(monkeypatch):
    valid = [{'related': False, 'topic': 'Mining/Industry', 'reason': 'No connection'}]
    assert llm_classifier._parse_results(json.dumps(valid), 1)[0]['topic'] == 'Irrelevant'
    for value in [[], {}, [{'related': 'false', 'topic': 'Irrelevant', 'reason': 'bad'}], [{'related': True, 'topic': 'unknown', 'reason': 'bad'}]]:
        with pytest.raises(ValueError):
            llm_classifier._parse_results(json.dumps(value), 1)
    def fail(**kwargs):
        raise RuntimeError('Test provider failure')
    monkeypatch.setitem(sys.modules, 'anthropic', SimpleNamespace(Anthropic=lambda **kwargs: SimpleNamespace(messages=SimpleNamespace(create=fail))))
    with pytest.raises(RuntimeError, match='no results were exported'):
        llm_classifier._call_api(['Kiruna mining'], settings(ANTHROPIC_API_KEY='test-only', LLM_MAX_RETRIES=1))


def test_llm_preserves_non_range_index(monkeypatch):
    monkeypatch.setattr(llm_classifier, '_call_api', lambda texts, cfg: [{'related': True, 'topic': 'Mining/Industry', 'reason': 'Mining'} for _ in texts])
    monkeypatch.setattr(llm_classifier.time, 'sleep', lambda delay: None)
    result = llm_classifier.classify(pd.DataFrame({'CONTENT': ['LKAB mining']}, index=[10]))
    assert result.at[10, 'Kiruna_Score'] == 4


def test_pipeline_forwards_configuration_and_handles_empty(tmp_path, monkeypatch):
    source, target = tmp_path / 'input.xlsx', tmp_path / 'result.xlsx'
    cfg = settings(INPUT_FILE=str(source), OUTPUT_FILE=str(target), MODE='semantic', SEMANTIC_THRESHOLD=.8, HIGH_VALUE_THRESHOLD=5)
    def scores(texts, passed_cfg):
        assert passed_cfg is cfg
        return [(.7, 'Mining/Industry') for text in texts]
    original_score_texts = semantic_classifier.score_texts
    monkeypatch.setattr(semantic_classifier, 'score_texts', scores)
    for texts in [['Kiruna mining is interesting.'], []]:
        pd.DataFrame({'CONTENT': texts}).to_excel(source, sheet_name='reply data', index=False)
        result = run(cfg)
        assert len(result) == len(texts)
        assert result['Kiruna_Related'].tolist() == (['No'] if texts else [])
        assert result['High_Value'].tolist() == (['No'] if texts else [])
        assert target.exists()
    assert original_score_texts([], cfg) == []


def test_cleaner_keeps_documented_emoticons():
    kept, deleted = _apply_filters(pd.DataFrame({'CONTENT': [':)', ':(', '...']}))
    assert kept['CONTENT'].tolist() == [':)', ':(']
    assert len(deleted) == 1


@pytest.mark.parametrize('script,sheet,column,output_args,result_files', [
    ('Dict/X/Post/Main.py', 'post data', 'Title/Description', ['--output-class1', 'one.xlsx', '--output-class2', 'two.xlsx', '--output-deleted', 'deleted.xlsx', '--output-combined', 'combined.xlsx'], ['one.xlsx', 'two.xlsx', 'deleted.xlsx']),
    ('Dict/X/Reply/Main.py', 'reply data', 'Title/Description', ['--output-kept', 'kept.xlsx', '--output-deleted', 'deleted.xlsx'], ['kept.xlsx', 'deleted.xlsx']),
    ('Dict/Raddit/Reply/main.py', 'reply data', 'CONTENT', ['--output', 'replies.xlsx'], ['replies.xlsx']),
])
def test_dictionary_commands(tmp_path, script, sheet, column, output_args, result_files):
    pd.DataFrame({'id': [1, 2, 3], column: ['Kiruna church relocation', 'LKAB mining', None]}).to_excel(tmp_path / 'input.xlsx', sheet_name=sheet, index=False)
    process = subprocess.run([sys.executable, str(ROOT / script), '--input', 'input.xlsx', *output_args], cwd=tmp_path, capture_output=True, text=True)
    assert process.returncode == 0, process.stderr
    rows = sum(len(frame) for filename in result_files for frame in pd.read_excel(tmp_path / filename, sheet_name=None).values())
    assert rows == 3


def test_multilingual_command_with_english_input(tmp_path):
    pd.DataFrame({'id': [1, 2], 'content': ['I absolutely love this wonderful place and the friendly people here.', None]}).to_csv(tmp_path / 'Kiruna_file.csv', index=False)
    process = subprocess.run([sys.executable, str(ROOT / 'VADER/VADER_Script/main.py')], cwd=tmp_path, capture_output=True, text=True)
    assert process.returncode == 0, process.stderr
    output = pd.read_excel(tmp_path / 'vader_results.xlsx', keep_default_na=False)
    assert output['sentiment_label'].tolist() == ['Positive', 'N/A']
    assert output['translation_status'].tolist() == ['original', 'missing']


def test_examples_do_not_execute_on_import():
    import runpy
    for path in [*ROOT.joinpath('SemanticDect').glob('*.py'), *[ROOT / 'VADER' / name for name in ['CoreUse.py', 'LongText.py', 'instantiation.py', 'monitor.py', 'core analysis.py']]]:
        namespace = runpy.run_path(str(path))
        assert callable(namespace['main'])


def test_hybrid_help():
    result = subprocess.run([sys.executable, '-m', 'Hybrid.classifier', '--help'], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert '--mode' in result.stdout


def test_invalid_hybrid_thresholds_do_not_load_a_model():
    from Hybrid.classifier.hybrid_classifier import classify as classify_hybrid
    with pytest.raises(ValueError, match='thresholds'):
        classify_hybrid(pd.DataFrame({'CONTENT': []}), settings(SEMANTIC_THRESHOLD=.8, HYBRID_HIGH_THRESHOLD=.4))


@pytest.mark.parametrize('cfg,message', [
    (settings(MODE='unknown'), 'MODE'),
    (settings(INPUT_FILE='same.xlsx', OUTPUT_FILE='same.xlsx'), 'different'),
])
def test_invalid_pipeline_settings_fail_before_reading_input(cfg, message):
    with pytest.raises(ValueError, match=message):
        run(cfg)


@pytest.mark.parametrize('folder,module', [('Dict/X/Post', 'Pipeline'), ('Dict/X/Reply', 'reply_pipeline'), ('Dict/Raddit/Reply', 'reply_pipeline')])
def test_dictionary_missing_columns_fail_before_classifying(monkeypatch, folder, module):
    pipeline = local_module(monkeypatch, folder, module)
    with pytest.raises(ValueError, match='Missing text column'):
        pipeline.run_pipeline(pd.DataFrame({'wrong_column': ['example']}))
