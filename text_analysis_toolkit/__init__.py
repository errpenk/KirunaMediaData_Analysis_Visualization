"""Small, pandas-free application API. Network translation is opt-in only."""
from .analysis import analyze, analyze_batches, classify, detect_language, prepare_batches, score_english
from .offline import OfflineTranslator
from .mymemory import MyMemoryTranslator

__all__ = ["analyze", "analyze_batches", "classify", "detect_language", "prepare_batches",
           "score_english", "OfflineTranslator", "MyMemoryTranslator"]
