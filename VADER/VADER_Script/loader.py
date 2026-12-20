
import pandas as pd
from pathlib import Path


def load_input(path: str) -> pd.DataFrame:
    """Keep CSV identifiers, blank lines and literal text such as NA intact."""
    ext = Path(path).suffix.lower()
    if ext == ".csv":
        for enc in ("utf-8", "utf-8-sig", "gbk", "latin-1"):
            try:
                return pd.read_csv(path, encoding=enc, dtype=str, keep_default_na=False, skip_blank_lines=False)
            except UnicodeDecodeError:
                continue
        raise ValueError("Unable to read CSV file. Please specify the encoding manually.")
    elif ext in (".xlsx", ".xls"):
        return pd.read_excel(path, dtype=object, keep_default_na=False)
    else:
        raise ValueError(f"Unsupported file format: {ext}. Please use CSV, XLSX or XLS.")
