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
        self.model = ctranslate2.Translator(str(root), device="cpu", compute_type="auto", inter_threads=1, intra_threads=2)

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
        batches = self.translate_many({text: language})
        try:
            while True:
                next(batches)
        except StopIteration as done:
            return done.value[text]

    def translate_many(self, items):
        """Yield progress after each batch, then return one complete translation per text."""
        results = {}
        pending = []
        parts = {}

        def infer():
            try:
                predictions = self.model.translate_batch(
                    [tokens for _, tokens in pending], target_prefix=[["__en__"] for _ in pending],
                    beam_size=2, max_decoding_length=448, no_repeat_ngram_size=4, return_end_token=True)
                for (text, _), prediction in zip(pending, predictions, strict=True):
                    tokens = prediction.hypotheses[0] if prediction.hypotheses else []
                    part = ""
                    if tokens[:1] == ["__en__"] and tokens[-1:] == ["</s>"]:
                        part = self.tokenizer.decode(tokens[1:-1]).strip()
                    parts[text].append(part)
            except (ValueError, RuntimeError):
                for text, _ in pending:
                    parts[text].append("")
            pending.clear()

        for text, language in items.items():
            tag = f"__{language.split('-')[0]}__"
            if tag not in self.tags:
                results[text] = None
                continue
            parts[text] = []
            for piece in self._chunks(self.tokenizer.encode(text, out_type=str)):
                pending.append((text, [tag, *piece, "</s>"]))
                if len(pending) == 8:
                    infer()
                    yield
        if pending:
            infer()
            yield
        for text, segments in parts.items():
            if not segments or not all(segments):
                results[text] = ""
            else:
                results[text] = " ".join(segments)
        return results
