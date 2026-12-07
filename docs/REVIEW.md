# Review notes

Scope: a local research toolkit, normally run by one analyst on Excel/CSV files. The review traced the supported dictionary, language, sentiment, and Hybrid entry points. It retained platform-specific research rules and historical source references.

Fixed problems:

- Case-sensitive and nonexistent imports prevented X/Reddit and Hybrid entry points from running. Hybrid now uses its actual package and passes caller configuration through classification and scoring.
- Reddit post configuration was replaced by a duplicate reply pipeline. Its paths and keyword rules were recovered from the original post script. The confidence calculation now follows that historical implementation; review the methodology before interpreting confidence as a calibrated probability.
- Empty tables caused division by zero or invalid filtering. Nullable text is normalized at the Reddit reply classifier boundary on pandas 2 and 3. Missing columns fail with a useful message before classification.
- API failures and malformed classification JSON could become false “irrelevant” results. API results are validated and exhausted retries stop processing before export.
- Missing VADER scores became neutral labels. Failed translations could be scored in their original non-English language. Missing values now stay missing; translation status is recorded.
- Language detection had an undefined-variable snippet and duplicate implementations. Sequential and parallel entry points now share one seeded detector.
- Importing the root sentiment script read a missing workbook immediately. Examples also downloaded models or data on import. File processing and downloads now require explicit execution.
- Dependency files contained Python or shell commands. Package installation is explicit; the sentiment runner no longer runs pip automatically.
- The report template referenced a missing stylesheet. It now references its existing CSS file.

No corpus or previously generated result was modified. Live translation, paid model calls, embedding downloads, and scientific accuracy require separate validation. The retained historical scripts are references, not supported production entry points.

Validation: regression tests cover real command-line entry points and XLSX/CSV round trips with synthetic data, empty inputs, missing sentiment values, failed translation, strict model-response parsing, non-default DataFrame indices, configuration overrides, and import-safe examples. A static check scans every remaining Python file for syntax errors and undefined names. CI runs these checks on Python 3.10 and 3.13 without API credentials or embedding weights.
