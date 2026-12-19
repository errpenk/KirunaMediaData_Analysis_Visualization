"""Translate with a user-supplied local CTranslate2 M2M100 directory."""
import json
from pathlib import Path
import re


class OfflineTranslator:
    """Load weights once per run. Never fetch a model, tokenizer or language pack."""

    def __init__(self, directory):
        root = Path(directory).expanduser()
        for filename in ("model.bin", "config.json", "shared_vocabulary.json", "sentencepiece.bpe.model"):
            if not (root / filename).is_file():
                raise ValueError(f"Missing local M2M100 file: {root / filename}")
        try:
            import ctranslate2
            import sentencepiece
        except ImportError as exc:
            raise RuntimeError("Local model mode requires ctranslate2 and sentencepiece.") from exc

        vocab = json.loads((root / "shared_vocabulary.json").read_text(encoding="utf-8"))
        self.tags = {token for token in vocab if re.fullmatch(r"__[a-z]{2,3}__", token)}
        if "__en__" not in self.tags:
            raise ValueError("Expected an M2M100 vocabulary with an English target tag.")
        self.tokenizer = sentencepiece.SentencePieceProcessor(
            model_file=str(root / "sentencepiece.bpe.model"))
        self.model = ctranslate2.Translator(str(root), device="cpu", compute_type="auto")

    @staticmethod
    def _chunks(pieces):
        # Prefer word boundaries and never silently lose the end of a long cell.
        start = 0
        while start < len(pieces):
            end = min(start + 192, len(pieces))
            if end < len(pieces):
                end = next((i for i in range(end, end - 32, -1) if pieces[i].startswith("▁")), end)
            yield pieces[start:end]
            start = end

    def translate(self, text, language):
        """Return None for unsupported languages and an empty string on incomplete output."""
        tag = f"__{language.split('-')[0]}__"
        if tag not in self.tags:
            return None
        pieces = self.tokenizer.encode(text, out_type=str)
        sources = [[tag, *chunk, "</s>"] for chunk in self._chunks(pieces)]
        if not sources:
            return ""
        predictions = self.model.translate_batch(
            sources, target_prefix=[["__en__"] for _ in sources], beam_size=2,
            max_batch_size=16, max_decoding_length=448, no_repeat_ngram_size=4,
            return_end_token=True)
        if len(predictions) != len(sources):
            return ""
        parts = []
        for prediction in predictions:
            if not prediction.hypotheses:
                return ""
            tokens = prediction.hypotheses[0]
            if not tokens or tokens[0] != "__en__" or tokens[-1] != "</s>":
                return ""
            part = self.tokenizer.decode(tokens[1:-1]).strip()
            if not part:
                return ""
            parts.append(part)
        return " ".join(parts)
