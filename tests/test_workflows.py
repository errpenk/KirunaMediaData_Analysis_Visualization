"""Regression checks use synthetic data and local analysis only."""
import importlib
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest

from VADER.VADER_Script.sentiment import run_vader, classify
from VADER.VADER_Script.language import prepare_english_text
from VADER_sentiment_analysis_script import analyze_file
from LanDect.detector import detect_languages_in_file

ROOT = Path(__file__).resolve().parents[1]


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


def test_configured_sentiment_command_with_english_input(tmp_path):
    pd.DataFrame({'id': [1, 2], 'content': ['I absolutely love this wonderful place and the friendly people here.', None]}).to_csv(tmp_path / 'Kiruna_file.csv', index=False)
    process = subprocess.run([sys.executable, str(ROOT / 'VADER/VADER_Script/main.py')], cwd=tmp_path, capture_output=True, text=True)
    assert process.returncode == 0, process.stderr
    output = pd.read_excel(tmp_path / 'vader_results.xlsx', keep_default_na=False)
    assert output['sentiment_label'].tolist() == ['Positive', 'N/A']
    assert output['analysis_status'].tolist() == ['ready', 'missing']


def test_examples_do_not_execute_on_import():
    import runpy
    for path in [ROOT / 'VADER' / name for name in ['CoreUse.py', 'LongText.py', 'instantiation.py', 'monitor.py', 'core analysis.py']]:
        namespace = runpy.run_path(str(path))
        assert callable(namespace['main'])


@pytest.mark.parametrize('folder,module', [('Dict/X/Post', 'Pipeline'), ('Dict/X/Reply', 'reply_pipeline'), ('Dict/Raddit/Reply', 'reply_pipeline')])
def test_dictionary_missing_columns_fail_before_classifying(monkeypatch, folder, module):
    pipeline = local_module(monkeypatch, folder, module)
    with pytest.raises(ValueError, match='Missing text column'):
        pipeline.run_pipeline(pd.DataFrame({'wrong_column': ['example']}))


@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    import socket
    def forbidden(*args, **kwargs):
        raise AssertionError('Network connections are forbidden in local analysis tests.')
    monkeypatch.setattr(socket.socket, 'connect', forbidden)
    monkeypatch.setattr(socket, 'create_connection', forbidden)


def test_local_language_preparation_preserves_non_english_and_missing(monkeypatch):
    from VADER.VADER_Script import language
    monkeypatch.setattr(language, 'detect_language', lambda text: 'en' if text == 'English text' else 'sv')
    original = pd.DataFrame({'content': ['English text', 'Svensk text', None]})
    result = run_vader(prepare_english_text(original, 'content'))
    assert result['content'].tolist() == original['content'].tolist()
    assert result['analysis_status'].tolist() == ['ready', 'english_required', 'missing']
    assert result['sentiment_label'].tolist()[1:] == ['N/A', 'N/A']
    assert result['text_for_vader'].tolist() == ['English text', '', '']
    assert 'analysis_status' not in original.columns


def test_configured_pipeline_runs_without_network(tmp_path, monkeypatch):
    main = local_module(monkeypatch, 'VADER/VADER_Script', 'main')
    source = tmp_path / 'input.csv'
    target = tmp_path / 'output.xlsx'
    pd.DataFrame({'content': [
        'I absolutely love this wonderful place and the friendly people here.',
        'Det här är en svensk mening om staden och människorna som bor där.',
        None,
    ]}).to_csv(source, index=False)
    monkeypatch.setattr(main.config, 'INPUT_FILE', str(source))
    monkeypatch.setattr(main.config, 'OUTPUT_FILE', str(target))
    main.main()
    result = pd.read_excel(target, keep_default_na=False)
    assert result['sentiment_label'].tolist() == ['Positive', 'N/A', 'N/A']
    assert result['analysis_status'].tolist() == ['ready', 'english_required', 'missing']


def test_no_retired_services_or_model_dependencies():
    import ast
    forbidden = {'anthropic', 'openai', 'sentence_transformers', 'transformers', 'torch', 'deep_translator', 'requests', 'httpx', 'nltk'}
    for path in ROOT.rglob('*.py'):
        if 'tests' in path.parts or '__pycache__' in path.parts:
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            modules = [item.name for item in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
            assert all(module.split('.')[0] not in forbidden for module in modules), path
    requirements = (ROOT / 'requirements.txt').read_text().lower()
    assert all(package not in requirements for package in ['anthropic', 'openai', 'sentence-transformers', 'deep-translator', 'torch', 'nltk'])
    assert not (ROOT / 'Hybrid').exists()
    assert not (ROOT / 'SemanticDect').exists()
    assert not (ROOT / 'VADER/VADER_Script/translator.py').exists()


def test_cli_scores_reviewed_translations_without_a_model(tmp_path):
    source, target = tmp_path / 'mixed.csv', tmp_path / 'scores.xlsx'
    english = 'I absolutely love the beautiful streets and friendly people in this city.'
    original = ['我非常喜欢这座城市和这里的居民。', english, '这里的冬天实在太冷了。', None]
    pd.DataFrame({'source': original, 'reviewed': [english, 'I hate it.', None, english]}).to_csv(source, index=False)
    process = subprocess.run(
        [sys.executable, str(ROOT / 'VADER_sentiment_analysis_script.py'),
         '--input', str(source), '--output', str(target), '--column', 'source',
         '--translation-column', 'reviewed'], capture_output=True, text=True)
    assert process.returncode == 0, process.stderr
    result = pd.read_excel(target, keep_default_na=False)
    assert result['source'].tolist() == original[:3] + ['']
    assert result['analysis_status'].tolist() == ['provided', 'ready', 'english_required', 'missing']
    assert result['text_for_vader'].tolist() == [english, english, '', '']
    assert result['sentiment'].tolist() == ['Positive', 'Positive', 'Unknown', 'Unknown']
    assert result['vader_compound'].tolist()[2:] == ['', '']


def test_translation_configuration_errors_are_explicit(tmp_path):
    df = pd.DataFrame({'source': ['Svenska']})
    with pytest.raises(ValueError, match='Missing translation column'):
        prepare_english_text(df, 'source', translation_column='en')
    with pytest.raises(ValueError, match='must be different'):
        prepare_english_text(df, 'source', translation_column='source')
    with pytest.raises(ValueError, match='Missing local M2M100'):
        prepare_english_text(df, 'source', model_dir=tmp_path)


def test_local_translation_statuses_and_row_order(monkeypatch):
    from VADER.VADER_Script import language
    calls = []

    class LocalModel:
        def __init__(self, path):
            assert path == 'local'

        def translate(self, text, lang):
            calls.append(text)
            if text == 'error':
                raise RuntimeError('translation failed')
            return {'sv': 'I hate the terrible noise.', 'same': 'same',
                    'unsupported': None, 'incomplete': '', 'foreign': 'svenska'}[text]

    monkeypatch.setattr(language, 'OfflineTranslator', LocalModel)
    monkeypatch.setattr(language, 'detect_language',
                        lambda s: 'unknown' if s == '?' else 'en' if s.startswith('I ') else 'sv')
    source = ['sv', 'sv', 'provided', 'same', 'error', 'unsupported', 'incomplete', 'foreign', '?']
    df = pd.DataFrame({'text': source, 'en': [None, None, 'I love it!'] + [None] * 6},
                      index=range(5, 14))
    result = run_vader(prepare_english_text(df, 'text', translation_column='en', model_dir='local'))
    assert list(result.index) == list(df.index)
    assert calls == ['sv', 'same', 'error', 'unsupported', 'incomplete', 'foreign']
    assert result['analysis_status'].tolist() == [
        'translated', 'translated', 'provided', 'translation_unverified', 'translation_failed',
        'unsupported_language', 'translation_failed', 'translation_unverified', 'unknown_language']
    assert result['sentiment_label'].tolist() == ['Negative', 'Negative', 'Positive'] + ['N/A'] * 6
    assert result['vader_compound'].iloc[3:].isna().all()


def test_local_m2m100_chunks_and_rejects_truncated_output():
    from types import SimpleNamespace
    from VADER.VADER_Script.offline_translation import OfflineTranslator
    translator = OfflineTranslator.__new__(OfflineTranslator)
    translator.tags = {'__zh__'}
    translator.tokenizer = SimpleNamespace(encode=lambda text, out_type: ['▁word'] * 250,
                                           decode=lambda tokens: ' '.join(tokens))
    predictions = [SimpleNamespace(hypotheses=[['__en__', word, '</s>']]) for word in ('first', 'last')]

    def predict(sources, **options):
        assert len(sources) == 2
        assert all(row[0] == '__zh__' and row[-1] == '</s>' for row in sources)
        assert sum(len(row)-2 for row in sources) == 250
        assert options['target_prefix'] == [['__en__'], ['__en__']]
        return predictions

    translator.model = SimpleNamespace(translate_batch=predict)
    assert translator.translate('input', 'zh-cn') == 'first last'
    assert translator.translate('input', 'unsupported') is None
    predictions[-1].hypotheses[0].pop()
    assert translator.translate('input', 'zh-tw') == ''


def test_configured_translation_column(tmp_path, monkeypatch):
    from VADER.VADER_Script import main
    source, target = tmp_path / 'input.csv', tmp_path / 'result.xlsx'
    pd.DataFrame({'content': ['Det här är en svensk mening om staden och människorna som bor där.'],
                  'english': ['I really like this beautiful city and the friendly people here.']}).to_csv(source, index=False)
    monkeypatch.setattr(main.config, 'INPUT_FILE', str(source))
    monkeypatch.setattr(main.config, 'OUTPUT_FILE', str(target))
    monkeypatch.setattr(main.config, 'TRANSLATION_COLUMN', 'english')
    main.main()
    result = pd.read_excel(target)
    assert result.loc[0, 'analysis_status'] == 'provided'
    assert result.loc[0, 'sentiment_label'] == 'Positive'
    assert result.loc[0, 'text_for_vader'] == result.loc[0, 'english']


@pytest.mark.parametrize('kind', ['xlsx', 'csv'])
def test_text_inputs_keep_literal_cells_and_string_ids(tmp_path, kind):
    from openpyxl import Workbook, load_workbook
    from VADER.VADER_Script.exporter import save_results

    source = tmp_path / f'records.{kind}'
    rows = [('001', 'NA'), ('002', 'NULL'), ('003', '=1+1'), ('004', 'https://example.org')]
    if kind == 'csv':
        source.write_text('id,text\n' + ''.join(f'{key},{value}\n' for key, value in rows), encoding='utf-8')
    else:
        book = Workbook()
        book.active.append(['id', 'text'])
        for row in rows:
            book.active.append(row)
        book.active['B4'].data_type = 's'
        book.save(source)
    scored = analyze_file(source, tmp_path / 'scores.xlsx', 'text')
    assert list(zip(scored.id, scored.text)) == rows
    detect_languages_in_file(source, 'text')
    save_results(scored, tmp_path / 'formatted.xlsx')
    for output in ['records_with_lang.xlsx', 'scores.xlsx', 'formatted.xlsx']:
        sheet = load_workbook(tmp_path / output).active
        assert list(sheet.iter_rows(min_row=2, max_col=2, values_only=True)) == rows
        assert sheet['B4'].data_type == 's'
        assert sheet['B5'].hyperlink is None


def test_csv_blank_lines_do_not_shift_scores(tmp_path):
    source = tmp_path / 'comments.csv'
    source.write_text('text\nI love it!\n\nI hate it.\n', encoding='utf-8')
    result = analyze_file(source, tmp_path / 'scores.csv', 'text')
    assert result.sentiment.tolist() == ['Positive', 'Unknown', 'Negative']
    assert len(detect_languages_in_file(source, 'text')) == 3
