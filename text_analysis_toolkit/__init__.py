"""Small, pandas-free application API. Translation runs offline."""
from .analysis import analyze, analyze_batches, classify, detect_language, prepare_batches, score_english
from .offline import OfflineTranslator

__all__ = ["analyze", "analyze_batches", "classify", "detect_language", "prepare_batches",
           "score_english", "OfflineTranslator"]
