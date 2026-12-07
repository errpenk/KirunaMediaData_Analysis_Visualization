"""
llm_classifier.py
-----------------
Plan B: classify comments by calling the Anthropic Claude API.

Each batch of comments is sent in a single API request with a structured
system prompt. Claude returns a JSON array with one object per comment,
containing the topic label, a relevance flag, and a short reasoning string.

------------
    pip install anthropic tqdm
"""

import json
import re
import time
import pandas as pd
from typing import Dict, List, Optional
from tqdm import tqdm

from . import config


# ---------------------------------------------------------------------------
# System prompt sent to Claude for every batch
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """You are an expert research assistant helping classify Reddit comments
for an academic study about Kiruna, Sweden — specifically its urban relocation project,
mining industry (LKAB), Sami indigenous culture, and Arctic environment.

For each numbered comment below, output ONLY a valid JSON array (no markdown fences,
no explanation text outside the array). The array must have exactly one object per comment.

Each object must have exactly these three keys:
  "related" : boolean  — true if the comment is relevant to Kiruna or its relocation context
  "topic"   : string   — one of the following labels (pick the single best fit):
                "Church/City Relocation"
                "Mining/Industry"
                "Aerospace"
                "Sami Culture"
                "Climate/Nature"
                "Place Name"
                "Tourism/Activities"
                "Nordic Life/Culture"
                "Irrelevant"
  "reason"  : string   — one concise sentence explaining the classification (max 15 words)

Classification rules:
- A tangential mention of Sweden or the Arctic without clear Kiruna context → Irrelevant
- City relocation, church demolition, or LKAB mine subsidance → Church/City Relocation (score 5)
- An emotional reaction ("wow", "cool") that is clearly responding to Kiruna content → Place Name
- Comments in Swedish, Finnish, or any other language: judge the meaning, not the language
- When in doubt between two topics, pick the more specific one
"""


# ---------------------------------------------------------------------------
# API call (single batch)
# ---------------------------------------------------------------------------

def _parse_results(raw, count, cfg=config):
    parsed = json.loads(raw)
    if not isinstance(parsed, list) or len(parsed) != count:
        raise ValueError("LLM response must contain one object per input row.")
    for result in parsed:
        if (not isinstance(result, dict) or type(result.get("related")) is not bool
                or result.get("topic") not in cfg.TOPIC_SCORE_MAP
                or not isinstance(result.get("reason"), str)):
            raise ValueError("Invalid LLM classification fields.")
        if not result["related"]:
            result["topic"] = "Irrelevant"
        elif result["topic"] == "Irrelevant":
            raise ValueError("A related row must have a relevant topic.")
    return parsed


def _call_api(batch_texts: List[str], cfg=config) -> List[Dict]:
    """
    Send one batch of texts to Claude and return the parsed JSON result list.

    Retries up to LLM_MAX_RETRIES times with exponential backoff on failure.
    Raises on exhausted retries so API failures cannot become research labels.
    """
    if not cfg.ANTHROPIC_API_KEY or cfg.ANTHROPIC_API_KEY == "YOUR_API_KEY_HERE":
        raise ValueError("Set ANTHROPIC_API_KEY before using LLM mode.")
    if cfg.LLM_MAX_RETRIES < 1:
        raise ValueError("LLM_MAX_RETRIES must be positive.")
    import anthropic

    client   = anthropic.Anthropic(api_key=cfg.ANTHROPIC_API_KEY)
    numbered = "\n".join(f"{i + 1}. {t}" for i, t in enumerate(batch_texts))
    user_msg = f"Classify these {len(batch_texts)} Reddit comments:\n\n{numbered}"

    for attempt in range(1, cfg.LLM_MAX_RETRIES + 1):
        try:
            response = client.messages.create(
                model=cfg.LLM_MODEL,
                max_tokens=cfg.LLM_MAX_TOKENS,
                system=_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_msg}],
            )
            raw = response.content[0].text.strip()

            # Strip any accidental markdown code fences the model may have added
            raw = re.sub(r"^```json\s*|```$", "", raw, flags=re.MULTILINE).strip()

            parsed = _parse_results(raw, len(batch_texts), cfg)

            return parsed

        except Exception as exc:
            print(f"[LLM] Attempt {attempt}/{cfg.LLM_MAX_RETRIES} failed: {exc}")
            if attempt < cfg.LLM_MAX_RETRIES:
                time.sleep(2 ** attempt)  # exponential backoff: 2s, 4s, 8s

    raise RuntimeError("LLM classification failed; no results were exported.")


# ---------------------------------------------------------------------------
# DataFrame-level classification
# ---------------------------------------------------------------------------

def classify(
    df: pd.DataFrame,
    indices: Optional[List[int]] = None,
    cfg=config,
) -> pd.DataFrame:
    """
    Classify comments using the Claude API and write results back into df.

    Parameters
    ----------
    df      : DataFrame with a CONTENT column (index must be intact).
    indices : Optional list of DataFrame index labels to classify.
              If None, all rows are classified.

    Returns
    -------
    The same DataFrame with Kiruna_Related, Kiruna_Topic, Kiruna_Score,
    and LLM_Reason columns populated for the targeted rows.
    """
    if indices is None:
        indices = df.index.tolist()

    print(
        f"\n[LLM] Classifying {len(indices)} comments "
        f"(model={cfg.LLM_MODEL}, batch_size={cfg.LLM_BATCH_SIZE})…"
    )

    # Initialise output columns if they do not exist yet
    for col in ["Kiruna_Related", "Kiruna_Topic", "Kiruna_Score", "LLM_Reason"]:
        if col not in df.columns:
            df[col] = 0 if col == "Kiruna_Score" else ""

    batch_size = cfg.LLM_BATCH_SIZE
    if batch_size < 1:
        raise ValueError("LLM_BATCH_SIZE must be positive.")

    for start in tqdm(range(0, len(indices), batch_size), desc="LLM batches"):
        batch_idx   = indices[start : start + batch_size]
        batch_texts = df.loc[batch_idx, "CONTENT"].tolist()
        results     = _call_api(batch_texts, cfg)

        for row_idx, res in zip(batch_idx, results):
            topic   = res.get("topic",   "Irrelevant")
            related = res.get("related", False)

            df.at[row_idx, "Kiruna_Related"] = "Yes" if related else "No"
            df.at[row_idx, "Kiruna_Topic"]   = topic
            df.at[row_idx, "Kiruna_Score"]   = cfg.TOPIC_SCORE_MAP.get(topic, 0)
            df.at[row_idx, "LLM_Reason"]     = res.get("reason", "")

        # Respect API rate limits between batches
        time.sleep(cfg.LLM_SLEEP_BETWEEN_BATCHES)

    return df
