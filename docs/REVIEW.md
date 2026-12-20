# Review notes

The language and VADER workflows can analyze text from any subject. The supplied dictionary classifiers are a Kiruna case study. The HTML report is a template.

CSV readers retain blank rows and literal strings such as `NA`, `NULL` and zero-padded identifiers. Excel readers preserve text cells. XLSX exports use XlsxWriter with automatic conversion of strings to formulas and hyperlinks disabled. Existing CSV outputs remain plain data files. Regression tests cover the detection, sentiment and formatted Excel paths.

Scope: a local research toolkit, normally run by one analyst on Excel/CSV files. Supported workflows use dictionary rules, local language detection, and the VADER sentiment lexicon. No external service calls or neural model downloads are needed at runtime.

Current structure:

- `Dict/`: platform-specific post/reply rules. Original research rules and historical source references are retained.
- `LanDect/`: one seeded detector shared by sequential and parallel commands.
- `VADER/` and the root sentiment command: local sentiment analysis. The configured workflow scores English text, including optional reviewed translations and locally translated text that passes an English check. It leaves unsupported and failed rows unscored.
- `Report/`: a static HTML/CSS template.

Earlier repairs corrected broken imports, missing Reddit post configuration, empty-table handling, nullable text on pandas 2/3, and missing-column validation. Dependency installation is explicit, scripts are import-safe, and the template uses its existing stylesheet. The Reddit post confidence rule follows its historical implementation and is not a calibrated probability.

The earlier neural classification, embeddings and translation integrations were removed. The optional MyMemory adapter now requires an explicit API or CLI choice. The default workflow stays local. No corpus or previously generated result was modified.

Validation uses synthetic CSV/XLSX fixtures, simulated model outputs, real command-line entry points, missing/empty inputs, and local sentiment checks. In-process tests block network connections; static checks verify that retired service/model dependencies are absent. CI runs tests and undefined-name/syntax checks on Python 3.10 and 3.13.

Research classification accuracy requires separate validation. Historical scripts are references rather than supported entry points. The sentence-scoring example splits on punctuation; abbreviations may need manual review.
