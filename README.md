# Kiruna Media Data — Analysis & Visualization

Python tools for filtering Kiruna-related X/Reddit posts and replies, detecting languages, scoring sentiment, and exploring semantic similarity. Raw datasets and trained models are not included.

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
| English sentiment | `python VADER_sentiment_analysis_script.py --input input.xlsx --column CONTENT --output sentiment.xlsx` | CSV/XLSX/XLS input; CSV/XLSX output |
| Multilingual sentiment | `python VADER/VADER_Script/main.py` | Edit `VADER/VADER_Script/config.py`; Google translation needs internet |

Edit each classifier's keyword/configuration file to change relevance rules. Post labels are **1 direct / 2 indirect / 0 irrelevant**. Reply pipelines use platform-specific topic scores and keep/delete recommendations; review these research choices before combining outputs. VADER uses **positive ≥ 0.05**, **negative ≤ −0.05**, otherwise neutral. Missing input and failed translations are not neutral observations.

## Optional semantic / AI classification

```sh
pip install -r Hybrid/requirements.txt
python -m Hybrid.classifier --input input.xlsx --output classified.xlsx --mode semantic
```

The input sheet defaults to `reply data` and requires `CONTENT`. Use `--sheet` to change it. Modes: `semantic` (local embeddings), `llm` (Anthropic), or `hybrid` (embeddings first, API for uncertain rows). Set `ANTHROPIC_API_KEY` in the environment for API modes; configure model names and thresholds in `Hybrid/classifier/config.py`. Without a key, hybrid mode uses semantic results. API failures stop processing rather than labeling rows irrelevant.

Embedding models download on first use; later local runs need the cached weights. For standalone embedding/clustering examples, install `SemanticDect/SemanticRequire.txt`, then run a script in `SemanticDect/`. Edit the example text or input path before processing a corpus.

## Checks and references

```sh
pip install -r requirements-dev.txt
python -m pytest -q
ruff check --select F821,F822,E9 .
```

`Report/template.html` is a static visualization template, not an automatic report generator. `Dict/*/Orgin/` contains historical research scripts; the truncated X reply source is retained as `.py.txt`. Unfinished IMDB/Flask sketches were removed from `VADER/adv/`; earlier revisions remain in Git history. See [review notes](docs/REVIEW.md) for fixes and validation limits.
