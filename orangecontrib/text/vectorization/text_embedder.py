"""Document embedding with local models."""
from __future__ import annotations

import warnings
from typing import Callable, Optional, Tuple

import numpy as np
from Orange.util import dummy_callback

from orangecontrib.text import Corpus
from orangecontrib.text.vectorization.base import BaseVectorizer
from orangecontrib.text.vectorization import local_models as lm

AGGREGATORS = ["Mean", "Sum", "Max", "Min"]
# fmt: off
FASTTEXT_LANGUAGES = [
    'en', 'sl', 'de', 'ar', 'az', 'bn', 'zh', 'da', 'nl', 'fi', 'fr', 'el',
    'he', 'hi', 'hu', 'id', 'it', 'ja', 'kk', 'ko', 'ne', 'no', 'nn', 'pl',
    'pt', 'ro', 'ru', 'es', 'sv', 'tg', 'tr'
]
# fmt: on

#: Embedders in the order shown in the widget; "use" is the short description
#: shown in the table, "description" its tooltip; "size" is the number of
#: parameters, "download" the approximate download size in MB
MODELS = {
    "harrier": {
        "use": "General purpose, multilingual",
        "name": "Harrier 270M",
        "description": "General-purpose multilingual embedder (94 languages, "
                       "including Slovenian).",
        "year": 2026, "size": "270 M", "dims": 640, "download": 573,
        "model": lm.Harrier,
    },
    "minilm": {
        "use": "Very fast, English",
        "name": "MiniLM L6",
        "description": "Very fast, English only.",
        "year": 2021, "size": "23 M", "dims": 384, "download": 46,
        "model": lm.MiniLM,
    },
    "e5-small": {
        "use": "Fast, multilingual",
        "name": "E5 Small",
        "description": "Fast multilingual embedder.",
        "year": 2023, "size": "118 M", "dims": 384, "download": 254,
        "model": lm.E5Small,
    },
    "nomic": {
        "use": "Long English documents",
        "name": "Nomic Embed v1.5",
        "description": "Long English documents.",
        "year": 2024, "size": "137 M", "dims": 768, "download": 277,
        "model": lm.Nomic,
    },
    "bge-m3": {
        "use": "Established multilingual",
        "name": "BGE-M3",
        "description": "Established multilingual embedder; slower.",
        "year": 2024, "size": "568 M", "dims": 1024, "download": 1154,
        "model": lm.BGEM3,
    },
    "qwen3": {
        "use": "High accuracy, multilingual; slow",
        "name": "Qwen3 0.6B",
        "description": "High-accuracy multilingual embedder; slowest.",
        "year": 2025, "size": "596 M", "dims": 1024, "download": 1208,
        "model": lm.Qwen3,
    },
    "specter2": {
        "use": "Scientific titles and abstracts",
        "name": "SPECTER2",
        "description": "Scientific publications: titles and abstracts "
                       "(English).",
        "year": 2023, "size": "110 M", "dims": 768, "download": 222,
        "model": lm.SPECTER2,
    },
    "sbert": {
        "use": "Multilingual; formerly on server",
        "name": "Multilingual SBERT",
        "description": "Multilingual sentence embedder; formerly computed "
                       "on a server.",
        "year": 2020, "size": "118 M", "dims": 384, "download": 246,
        "model": lm.SBERT,
    },
    "fasttext": {
        "use": "Word vectors of preprocessed tokens",
        "name": "fastText",
        "description": "Aggregated word vectors of preprocessed tokens; "
                       "words outside the 200,000 most frequent are ignored.",
        "year": 2018, "size": "60 M", "dims": 300, "download": 122,
        "model": lm.FastTextModel,
    },
}
DEFAULT_EMBEDDER = "harrier"


def max_tokens(embedder: str) -> Optional[int]:
    model = MODELS[embedder]["model"]
    return getattr(model, "MaxTokens", None)


class TextEmbedder(BaseVectorizer):
    """
    Embeds documents with a local model from `MODELS`.

    Transformer models embed document texts, truncated to the model's
    `MaxTokens` (see `n_truncated` after the transformation), and return
    L2-normalized embeddings. fastText aggregates word vectors of the corpus's
    tokens (`corpus.ngrams`) for the given language (default: corpus language).
    """

    def __init__(
        self,
        embedder: str = DEFAULT_EMBEDDER,
        language: Optional[str] = None,
        aggregator: str = "Mean",
    ):
        assert embedder in MODELS, f"Embedder should be one of {list(MODELS)}"
        assert aggregator in AGGREGATORS
        self.embedder = embedder
        self.language = language
        self.aggregator = aggregator
        self.n_truncated = 0

    @property
    def is_fasttext(self) -> bool:
        return self.embedder == "fasttext"

    def model(self, language: Optional[str] = None) -> lm.LocalModel:
        if self.is_fasttext:
            language = self.language or language
            if language not in FASTTEXT_LANGUAGES:
                raise ValueError(
                    "fastText embedding does not support the corpus language."
                )
            return lm.FastTextModel(language)
        return MODELS[self.embedder]["model"]()

    def _transform(
        self, corpus: Corpus, _, callback: Callable = dummy_callback
    ) -> Tuple[Optional[Corpus], Optional[Corpus]]:
        """
        Returns:
            Corpus with embeddings (None if no document was embedded) and a
            corpus of skipped documents (None if none were skipped).
        """
        model = self.model(corpus.language)
        if not model.is_cached():
            model.download()
        self.n_truncated = 0
        if self.is_fasttext:
            embs = model.embed(list(corpus.ngrams), self.aggregator, callback)
        else:
            embs, truncated = model.embed(corpus.documents, callback)
            self.n_truncated = int(truncated.sum())

        skipped = np.array([e is None for e in embs], dtype=bool)
        new_corpus = None
        if not np.all(skipped):
            embedded = np.vstack([e for e in embs if e is not None])
            new_corpus = corpus[~skipped].extend_attributes(
                embedded.astype(float),
                [f"Dim{i + 1}" for i in range(embedded.shape[1])],
                var_attrs={"embedding-feature": True, "hidden": True},
            )
        skipped_corpus = None
        if np.any(skipped):
            skipped_corpus = corpus[skipped].copy()
            skipped_corpus.name = "Skipped documents"
            warnings.warn(
                "Some documents were not embedded since they have no known "
                "words.",
                RuntimeWarning,
            )
        return new_corpus, skipped_corpus

    def report(self) -> Tuple[Tuple[str, str], ...]:
        items = (("Embedder", MODELS[self.embedder]["name"]),)
        if self.is_fasttext:
            from orangecontrib.text.language import ISO2LANG

            items += (
                ("Language", ISO2LANG.get(self.language, self.language)),
                ("Aggregator", self.aggregator),
            )
        else:
            items += (("Max. tokens", str(max_tokens(self.embedder))),)
        return items
