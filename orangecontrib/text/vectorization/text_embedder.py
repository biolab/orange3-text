"""Document embedding with local models."""
from __future__ import annotations

import warnings
from typing import Callable, List, Optional, Sequence, Tuple, Union

import numpy as np
from Orange.data import Domain, Table, Variable
from Orange.data.util import SharedComputeValue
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
    "e5-small": {
        "use": "Fast, multilingual",
        "name": "E5 Small",
        "description": "Fast multilingual embedder.",
        "year": 2023, "size": "118 M", "dims": 384, "download": 70,
        "model": lm.E5Small,
    },
    "harrier": {
        "use": "General purpose, multilingual",
        "name": "Harrier 270M",
        "description": "General-purpose multilingual embedder (94 languages, "
                       "including Slovenian).",
        "year": 2026, "size": "270 M", "dims": 640, "download": 156,
        "model": lm.Harrier,
    },
    "minilm": {
        "use": "Very fast, English",
        "name": "MiniLM L6",
        "description": "Very fast, English only.",
        "year": 2021, "size": "23 M", "dims": 384, "download": 13,
        "model": lm.MiniLM,
        "english_only": True,
    },
    "potion": {
        "use": "Fastest, English",
        "name": "Potion 8M",
        "description": "By far the fastest and smallest, suitable for large "
                       "collections; less accurate. English only.",
        "year": 2024, "size": "8 M", "dims": 256, "download": 4,
        "model": lm.Potion,
        "english_only": True,
    },
    "nomic": {
        "use": "Long English documents",
        "name": "Nomic Embed v1.5",
        "description": "Long English documents.",
        "year": 2024, "size": "137 M", "dims": 768, "download": 77,
        "model": lm.Nomic,
        "english_only": True,
    },
    "bge-m3": {
        "use": "Established multilingual",
        "name": "BGE-M3",
        "description": "Established multilingual embedder; slower.",
        "year": 2024, "size": "568 M", "dims": 1024, "download": 323,
        "model": lm.BGEM3,
    },
    "qwen3": {
        "use": "High accuracy, multilingual; slow",
        "name": "Qwen3 0.6B",
        "description": "High-accuracy multilingual embedder; slowest.",
        "year": 2025, "size": "596 M", "dims": 1024, "download": 337,
        "model": lm.Qwen3,
    },
    "specter2": {
        "use": "Scientific titles and abstracts",
        "name": "SPECTER2",
        "description": "Scientific publications: titles and abstracts "
                       "(English).",
        "year": 2023, "size": "110 M", "dims": 768, "download": 63,
        "model": lm.SPECTER2,
        "english_only": True,
    },
    "sbert": {
        "use": "Multilingual; formerly on server",
        "name": "Multilingual SBERT",
        "description": "Multilingual sentence embedder; formerly computed "
                       "on a server.",
        "year": 2020, "size": "118 M", "dims": 384, "download": 70,
        "model": lm.SBERT,
    },
    "fasttext": {
        "use": "Word vectors of preprocessed tokens",
        "name": "fastText",
        "description": "Aggregated word vectors of preprocessed tokens; "
                       "words outside the 200,000 most frequent are ignored.",
        "year": 2018, "size": "60 M", "dims": 300, "download": 35,
        "model": lm.FastTextModel,
    },
    "numberbatch": {
        "use": "Related words and concepts",
        "name": "Numberbatch",
        "description": "Aggregated word vectors that include knowledge from "
                       "ConceptNet; good for finding related words.",
        "year": 2019, "size": "109 M", "dims": 300, "download": 63,
        "model": lm.NumberbatchModel,
    },
}
DEFAULT_EMBEDDER = "e5-small"


def uses_word_vectors(embedder: str) -> bool:
    """Does the embedder aggregate vectors of tokens in a chosen language?"""
    return issubclass(MODELS[embedder]["model"], lm.WordVectors)


def max_tokens(embedder: str, limit: Optional[int] = None) -> Optional[int]:
    """
    Number of tokens to which documents are truncated (None if they are not),
    if the limit is set by the user
    """
    tokens = getattr(MODELS[embedder]["model"], "MaxTokens", None)
    return min(tokens, limit) if tokens and limit else tokens


class SharedEmbedding:
    """
    Embedding of documents from new data; the shared part of compute values of
    embedding features.

    Instances are equal if they embed into the same space, disregarding which
    text features are embedded. Separately embedded corpora thus have equal
    features, even if their texts are in differently named variables.

    Args:
        embedder: embedder with a fixed language
        text_features: text features of the original corpus
        preprocessor: preprocessor of the original corpus; used by embedders
            with word vectors
    """

    def __init__(self, embedder: TextEmbedder, text_features: Sequence[Variable],
                 preprocessor: Optional[Callable] = None):
        self.embedder = embedder
        self.text_features = list(text_features)
        self.preprocessor = preprocessor

    def __call__(self, data: Table) -> Optional[np.ndarray]:
        """Return embeddings, or None if data does not contain the text"""
        corpus = self._corpus(data)
        if corpus is None:
            return None
        if self.preprocessor is not None and not corpus.has_tokens():
            corpus = self.preprocessor(corpus)
        embeddings, _ = self.embedder.embed(corpus)
        dims = MODELS[self.embedder.embedder]["dims"]
        missing = np.full(dims, np.nan)
        return np.array(
            [missing if e is None else e for e in embeddings], dtype=float
        ).reshape(len(data), dims)

    def _corpus(self, data: Table) -> Optional[Corpus]:
        """
        Corpus with text features of the original corpus or, if data does not
        have them, with text features chosen in data (if it is a corpus).
        """
        features = self.text_features
        if not all(f in data.domain or f.compute_value for f in features):
            if not isinstance(data, Corpus) or not data.text_features:
                return None
            features = data.text_features
        if isinstance(data, Corpus) and list(data.text_features) == features:
            return data
        table = data.transform(Domain([], metas=features))
        return Corpus.from_numpy(
            table.domain, table.X, metas=table.metas, text_features=features,
            language=table.attributes.get("language"),
        )

    def __eq__(self, other):
        return type(self) is type(other) and self.embedder == other.embedder

    def __hash__(self):
        return hash((type(self), self.embedder))


class EmbeddingComputeValue(SharedComputeValue):
    """Compute value for a dimension of the embedding"""

    def __init__(self, compute_shared: SharedEmbedding, dim: int):
        super().__init__(compute_shared)
        self.dim = dim

    def compute(self, data: Table, shared_data: Optional[np.ndarray]) -> np.ndarray:
        if shared_data is None:
            return np.full(len(data), np.nan)
        return shared_data[:, self.dim]

    def __eq__(self, other):
        return super().__eq__(other) and self.dim == other.dim

    def __hash__(self):
        return hash((super().__hash__(), self.dim))


class TextEmbedder(BaseVectorizer):
    """
    Embeds documents with a local model from `MODELS`.

    Transformer models embed document texts, truncated to the model's
    `MaxTokens`, if any (see `n_truncated` after the transformation), and return
    L2-normalized embeddings. fastText and Numberbatch aggregate vectors of the
    corpus's tokens (`corpus.ngrams`) for the given language (default: corpus language).

    Embedding is faster if documents are truncated to fewer tokens, which are
    given with `token_limit`.

    Some transformer models accept an instruction, which defines the kind of
    similarity (see `Instructions` of the model; default: the first of them).
    """
    instruction = None
    token_limit = None

    def __init__(
        self,
        embedder: str = DEFAULT_EMBEDDER,
        language: Optional[str] = None,
        aggregator: str = "Mean",
        instruction: Optional[str] = None,
        token_limit: Optional[int] = None,
    ):
        assert embedder in MODELS, f"Embedder should be one of {list(MODELS)}"
        assert aggregator in AGGREGATORS
        self.embedder = embedder
        self.language = language
        self.aggregator = aggregator
        if not self.uses_word_vectors:
            model = MODELS[embedder]["model"]
            self.instruction = instruction or model.default_instruction()
            self.token_limit = token_limit
        self.n_truncated = 0

    @property
    def uses_word_vectors(self) -> bool:
        return uses_word_vectors(self.embedder)

    def model(self, language: Optional[str] = None) -> lm.LocalModel:
        if self.uses_word_vectors:
            language = self.language or language
            model = MODELS[self.embedder]["model"]
            if language not in FASTTEXT_LANGUAGES \
                    or language in model.MissingLanguages:
                raise ValueError(
                    f"{MODELS[self.embedder]['name']} does not support the "
                    "chosen language."
                )
            return model(language)
        return MODELS[self.embedder]["model"](self.instruction, self.token_limit)

    def _space(self) -> Tuple:
        """Settings that define the embedding space"""
        if self.uses_word_vectors:
            return self.embedder, self.language, self.aggregator
        return self.embedder, self.instruction, \
            max_tokens(self.embedder, self.token_limit)

    def __eq__(self, other):
        return type(self) is type(other) and self._space() == other._space()

    def __hash__(self):
        return hash((type(self), self._space()))

    def embed(
        self, corpus: Corpus, callback: Callable = dummy_callback
    ) -> Tuple[Union[np.ndarray, List[Optional[np.ndarray]]], int]:
        """
        Embed documents; download the model if necessary.

        Returns:
            Embeddings (None for documents that can not be embedded) and the
            number of truncated documents.
        """
        model = self.model(corpus.language)
        if not model.is_cached():
            model.download()
        if self.uses_word_vectors:
            return model.embed(list(corpus.ngrams), self.aggregator, callback), 0
        embeddings, truncated = model.embed(corpus.documents, callback)
        return embeddings, int(truncated.sum())

    def _transform(
        self, corpus: Corpus, _, callback: Callable = dummy_callback
    ) -> Tuple[Optional[Corpus], Optional[Corpus]]:
        """
        Returns:
            Corpus with embeddings (None if no document was embedded) and a
            corpus of skipped documents (None if none were skipped).
        """
        embs, self.n_truncated = self.embed(corpus, callback)
        skipped = np.array([e is None for e in embs], dtype=bool)
        new_corpus = None
        if not np.all(skipped):
            embedded = np.vstack([e for e in embs if e is not None])
            shared = SharedEmbedding(
                TextEmbedder(
                    self.embedder, self.language or corpus.language,
                    self.aggregator, self.instruction, self.token_limit
                ),
                corpus.text_features,
                corpus.used_preprocessor if self.uses_word_vectors else None,
            )
            new_corpus = corpus[~skipped].extend_attributes(
                embedded.astype(float),
                [f"Dim{i + 1}" for i in range(embedded.shape[1])],
                compute_values=[
                    EmbeddingComputeValue(shared, i)
                    for i in range(embedded.shape[1])
                ],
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
        if self.uses_word_vectors:
            from orangecontrib.text.language import ISO2LANG

            items += (
                ("Language", ISO2LANG.get(self.language, self.language)),
                ("Aggregator", self.aggregator),
            )
        else:
            if self.instruction is not None:
                items += (("Instruction", self.instruction or "None"),)
            tokens = max_tokens(self.embedder, self.token_limit)
            if tokens is not None:
                items += (("Max. tokens", str(tokens)),)
        return items
