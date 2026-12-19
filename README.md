# Kiruna Media Data — Analysis & Visualization

Local Python tools for filtering Kiruna-related X/Reddit posts and replies, detecting languages, and scoring sentiment with VADER. Optional translation uses a reviewed English column or an existing local model. The analysis runs offline and never downloads weights. Raw datasets and model files are excluded.

## Setup

Use Python 3.10+ and a virtual environment:

```sh
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

Run commands from the repository root. Input paths are relative to your current directory.

| Task | Entry point | Configuration |
| --- | --- | --- |
| X posts | `python Dict/X/Post/Main.py --help` | XLSX; default text column: `Title/Description` |
| X replies | `python Dict/X/Reply/Main.py --help` | XLSX; default text column: `Title/Description` |
| Reddit posts | `python Dict/Raddit/Main.py` | Edit paths and columns in `Dict/Raddit/PostConfig.py` |
| Reddit replies | `python Dict/Raddit/Reply/main.py --help` | XLSX; text column: `CONTENT` |
| Language detection | `python LanDect/detector.py input.xlsx --column CONTENT --workers 4` | CSV/XLSX; writes `input_with_lang.xlsx` |
| English sentiment | `python VADER_sentiment_analysis_script.py --input input.xlsx --column CONTENT --output sentiment.xlsx` | English CSV/XLSX/XLS input; CSV/XLSX output |
| Multilingual sentiment | `python VADER_sentiment_analysis_script.py --input input.xlsx --column CONTENT --translation-column English --output scores.xlsx` | Use a reviewed English column or a local model as described below |
| Configured sentiment | `python VADER/VADER_Script/main.py` | Edit `VADER/VADER_Script/config.py`; XLSX output with language/status columns |

Edit each classifier's keyword/configuration file to change relevance rules. Post labels are **1 direct / 2 indirect / 0 irrelevant**. Reply pipelines use platform-specific topic scores and keep/delete recommendations; review these research choices before combining outputs.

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

## Checks and references

```sh
pip install -r requirements-dev.txt
python -m pytest -q
ruff check --select F821,F822,E9 .
```

`Report/template.html` is a static visualization template, not an automatic report generator. `Dict/*/Orgin/` contains historical research scripts; the truncated X reply source is retained as `.py.txt`. See [review notes](docs/REVIEW.md) for fixes and validation limits.
