# Kiruna Media Data — Analysis & Visualization

Local Python tools for filtering Kiruna-related X/Reddit posts and replies, detecting languages, and scoring sentiment with VADER. No AI services, API keys, automatic translation, or model downloads are used. Raw datasets are not included.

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
| Configured sentiment | `python VADER/VADER_Script/main.py` | Edit `VADER/VADER_Script/config.py`; XLSX output with language/status columns |

Edit each classifier's keyword/configuration file to change relevance rules. Post labels are **1 direct / 2 indirect / 0 irrelevant**. Reply pipelines use platform-specific topic scores and keep/delete recommendations; review these research choices before combining outputs.

VADER uses **positive ≥ 0.05**, **negative ≤ −0.05**, otherwise neutral. It expects English text. The configured workflow preserves non-English text but leaves its sentiment unscored (`N/A`, `analysis_status=english_required`). To score it, supply an English text column prepared separately. Missing text remains missing, not neutral.

## Checks and references

```sh
pip install -r requirements-dev.txt
python -m pytest -q
ruff check --select F821,F822,E9 .
```

`Report/template.html` is a static visualization template, not an automatic report generator. `Dict/*/Orgin/` contains historical research scripts; the truncated X reply source is retained as `.py.txt`. See [review notes](docs/REVIEW.md) for fixes and validation limits.
