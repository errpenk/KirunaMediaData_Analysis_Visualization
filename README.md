# Text Analysis Toolkit

Analyze comments, survey responses, reviews and other short texts locally with Python. Detect languages, use reviewed translations or an optional offline model, and score English sentiment with VADER. The language and sentiment tools accept your own text column.

The repository also includes the Kiruna research rules for X and Reddit and a static HTML report template. The Kiruna Archive workspace uses an adapted subset of the rules. No dataset or model weights are bundled.

## Setup

Use Python 3.10+ and a virtual environment.

```sh
git clone https://github.com/errpenk/text-analysis-toolkit.git
cd text-analysis-toolkit
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

If you cloned the former Kiruna repository, update the existing checkout with `git remote set-url origin https://github.com/errpenk/text-analysis-toolkit.git`. The directory can keep its current name.

## Quick start

Save the following UTF-8 sample as `feedback.csv` in the repository root. Each row represents one comment.

```csv
id,comment,english
001,I love the friendly staff and the new reading room.,
002,Jag är besviken på de långa väntetiderna på biblioteket.,I am disappointed by the long waits at the library.
003,The library opens at nine every weekday.,
```

```sh
python LanDect/detector.py feedback.csv --column comment
python VADER_sentiment_analysis_script.py --input feedback.csv --column comment --translation-column english --output scores.xlsx
```

Open `feedback_with_lang.xlsx` for language labels and `scores.xlsx` for the text used in scoring, translation status and sentiment. For English-only data, omit `--translation-column english`. These commands work offline after setup.

## General workflows

Run commands from the repository root. Paths are relative to your current directory. Use a unique header for each column.

| Task | Entry point | Configuration |
| --- | --- | --- |
| Language detection | `python LanDect/detector.py input.xlsx --column CONTENT --workers 4` | CSV/XLSX; writes `input_with_lang.xlsx` |
| English sentiment | `python VADER_sentiment_analysis_script.py --input input.xlsx --column CONTENT --output sentiment.xlsx` | English CSV/XLSX/XLS input; CSV/XLSX output |
| Multilingual sentiment | `python VADER_sentiment_analysis_script.py --input input.xlsx --column CONTENT --translation-column English --output scores.xlsx` | Use a reviewed English column or a local model as described below |
| Configured sentiment | `python VADER/VADER_Script/main.py` | Edit `VADER/VADER_Script/config.py`; XLSX output with language/status columns |

CSV columns are read as text so identifiers such as `001` retain their leading zeros. Literal `NA` and `NULL` remain text. Use empty cells for missing values. Use XLSX for spreadsheet viewing, especially when text starts with `=`. A CSV reader may infer numeric types or formulas when opening raw CSV files.

## Offline translation before VADER

The original English command still expects English input. For mixed-language data choose one or both options below. The configured script supports the same settings in `VADER/VADER_Script/config.py`.

| Option | Config setting | What to provide |
| --- | --- | --- |
| `--translation-column English` | `TRANSLATION_COLUMN = "English"` | Reviewed English translations in the same rows as the original text. This mode needs only the base dependencies. |
| `--model-dir /path/to/m2m100` | `MODEL_DIR = "/path/to/m2m100"` | An existing [M2M100 CTranslate2 directory](https://huggingface.co/jncraton/m2m100_418M-ct2-int8) on your computer. |

For local inference the Python environment must already have `ctranslate2` and `sentencepiece`. Use a directory containing `model.bin`, `config.json`, `shared_vocabulary.json` and `sentencepiece.bpe.model`. No keys or hosted services are involved. A missing model or dependency produces an error before scoring. Keep the model outside the repository.

```sh
python VADER_sentiment_analysis_script.py --input posts.csv --column CONTENT --model-dir /path/to/m2m100 --output scores.csv
```

The pipeline preserves the original rows. It writes the detected source language to `detected_lang`, the exact English input to `text_for_vader` and the outcome to `analysis_status`.

- `ready` means the detector identified English. VADER uses the original text.
- `provided` means the selected translation column supplied a nonempty value. Check this column first because the workflow trusts it as English.
- `translated` means the local model filled a gap and the resulting text passed a second English language check.
- `missing`, `english_required`, `unknown_language`, `unsupported_language`, `translation_failed` and `translation_unverified` have no score. The CLI labels these rows `Unknown` and the configured script uses `N/A`.

VADER labels compound scores of at least 0.05 positive and at most −0.05 negative. Other scored values are neutral. Report original and translated counts separately. Short comments, names, irony and mixed languages can affect both detection and sentiment. Review a sample of the translations before interpreting results.

## Kiruna case study

The dictionary filters use Kiruna-specific place names, topics and thresholds. Review these rules before applying them to a different subject. The `Raddit` folder retains its original spelling for compatibility.

| Task | Entry point | Configuration |
| --- | --- | --- |
| X posts | `python Dict/X/Post/Main.py --help` | XLSX; default text column: `Title/Description` |
| X replies | `python Dict/X/Reply/Main.py --help` | XLSX; default text column: `Title/Description` |
| Reddit posts | `python Dict/Raddit/Main.py` | Edit paths and columns in `Dict/Raddit/PostConfig.py` |
| Reddit replies | `python Dict/Raddit/Reply/main.py --help` | XLSX; text column: `CONTENT` |

Post labels are 1 for direct relevance, 2 for indirect relevance and 0 for unrelated posts. Reply pipelines use platform-specific topic scores and keep/delete recommendations. Review these decisions before combining results.

## Checks and references

```sh
pip install -r requirements-dev.txt
python -m pytest -q
ruff check --select F821,F822,E9 .
```

`Report/template.html` is a static visualization template that you can populate with your results. `Dict/*/Orgin/` contains historical research scripts; the truncated X reply source is retained as `.py.txt`. See [review notes](docs/REVIEW.md) for fixes and validation limits.
