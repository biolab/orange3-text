"""
Local text embedding models.

Weights of transformer models are converted from Hugging Face to float16 NumPy
archives (`TransformerModel.convert_from_hf`); fastText models are reduced to
the most frequent words of Common Crawl vectors
(`FastTextModel.convert_from_source`) and ConceptNet Numberbatch is split by
languages (`NumberbatchModel.convert_from_source`). Like Image Analytics' embedders,
converted models are downloaded from a Hugging Face repository (`HF_REPO_ID`)
on first use and stored in Orange's data directory. Transformers are computed
with NumPy (see `numpy_transformers.py`).
"""
from __future__ import annotations

import gzip
import hashlib
import io
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from itertools import groupby
from typing import Callable, ClassVar, Iterator, Sequence

import filelock
import numpy as np
import requests
from threadpoolctl import threadpool_limits

from orangecontrib.text.vectorization import numpy_transformers as nt
from orangecontrib.text.vectorization.quantization import (
    load_weights,
    quantize_weights,
)

HF_REPO_ID = "orange-data-mining/text-embedders"
HF_URL = "https://huggingface.co/{repo}/resolve/main/{filename}"

ProgressCallback = Callable[[int, int], None]


def cached_path(filename: str) -> str:
    """Return the path of a model file in the local model directory."""
    from Orange.misc.environ import data_dir

    return os.path.join(
        data_dir(versioned=False), "orangecontrib.text", "hub", filename
    )


@contextmanager
def atomic_update(path: str, mode="wb", **kwargs):
    """
    Yield a file open for writing; on success, atomically replace `path`
    with it.
    """
    dirname, basename = os.path.dirname(path), os.path.basename(path)
    os.makedirs(dirname, exist_ok=True)
    fd, fn = tempfile.mkstemp(dir=dirname, suffix=f"{basename}-")
    try:
        with open(fd, mode, **kwargs) as f:
            yield f
        os.chmod(fn, 0o644)
    except BaseException:
        try:
            os.unlink(fn)
        except OSError:
            pass
        raise
    os.replace(fn, path)


def download_url_to_file(
    url: str,
    dst: str,
    *,
    force=False,
    progress_callback: ProgressCallback | None = None,
) -> None:
    """Download content of `url` to `dst` local path."""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with filelock.FileLock(dst + ".lock"):
        if os.path.isfile(dst) and not force:
            return
        with atomic_update(dst) as f, requests.get(url, stream=True) as s:
            s.raise_for_status()  # do not create `dst` on errors
            try:
                size = int(s.headers.get("content-length", ""))
            except ValueError:
                size = -1
            count = 0
            for chunk in s.iter_content(chunk_size=2**16):
                f.write(chunk)
                count += len(chunk)
                if progress_callback:
                    progress_callback(count, size)


class LocalModel:
    """A model whose files are downloaded from `HF_REPO_ID`."""

    #: Model name; used for file and cache names
    name: str

    @property
    def files(self) -> list[str]:
        raise NotImplementedError

    def is_cached(self) -> bool:
        return all(os.path.isfile(cached_path(f)) for f in self.files)

    def download(
        self, *, force=False, progress_callback: ProgressCallback | None = None
    ) -> None:
        for filename in self.files:
            url = HF_URL.format(repo=HF_REPO_ID, filename=filename)
            download_url_to_file(
                url,
                cached_path(filename),
                force=force,
                progress_callback=progress_callback,
            )

    def upload_to_hf(self) -> None:
        """Upload converted model files to the Hugging Face Hub."""
        import huggingface_hub

        for filename in self.files:
            huggingface_hub.upload_file(
                path_or_fileobj=cached_path(filename),
                path_in_repo=filename,
                repo_id=HF_REPO_ID,
                repo_type="model",
            )


class TransformerModel(LocalModel):
    """
    A transformer (sentence embedding) model. A document embedding is a pooled
    and L2-normalized embedding of its tokens.
    """

    #: Hugging Face model id of the original model
    HFSource: ClassVar[str]
    #: File with weights in `HFSource`
    WeightsFile: ClassVar[str] = "model.safetensors"
    #: Network class and its arguments
    Network: ClassVar[type[nt.Network]]
    NetworkArgs: ClassVar[dict]
    #: Pooling of token embeddings: "mean", "cls" or "last"
    Pooling: ClassVar[str]
    #: Names and texts of suggested instructions, which tell the model what kind
    #: of similarity matters; the first is the default. They are chosen for
    #: symmetric tasks (clustering, classification, similarity), not retrieval.
    #: An empty instruction means that the model gets only the document.
    #: Empty for models trained without instructions.
    Instructions: ClassVar[dict[str, str]] = {}
    #: Text with an instruction, prepended to each document
    PromptTemplate: ClassVar[str] = "{}"
    #: Does the model accept any instruction or only those in `Instructions`?
    CustomInstructions: ClassVar[bool] = False
    #: Documents are truncated to this number of tokens (prompt included);
    #: for long-context models it is below the model's limit to bound time
    #: and memory on CPU; None if there is no limit
    MaxTokens: ClassVar[int | None]

    #: Batches are limited by the number of tokens and documents
    BatchTokens = 2048
    BatchSize = 32
    #: Maximal number of batches computed in parallel
    MaxThreads = 8

    def __init__(
        self, instruction: str | None = None, token_limit: int | None = None
    ):
        """
        Args:
            instruction: one of `Instructions` or, if allowed, any instruction
            token_limit: if given, `MaxTokens` is decreased to it
        """
        if token_limit is not None and self.MaxTokens is not None:
            self.MaxTokens = min(self.MaxTokens, token_limit)
        self._tokenizer = None
        self.prompt = self.prompt_for(instruction)

    @classmethod
    def default_instruction(cls) -> str | None:
        return next(iter(cls.Instructions.values()), None)

    @classmethod
    def prompt_for(cls, instruction: str | None = None) -> str:
        """Prompt with the given (or the default) instruction"""
        instruction = instruction or cls.default_instruction()
        if not instruction:
            return ""
        if not cls.CustomInstructions \
                and instruction not in cls.Instructions.values():
            raise ValueError(f"{cls.name} does not support this instruction.")
        return cls.PromptTemplate.format(instruction)

    @property
    def model_filename(self) -> str:
        return f"{self.name}-q4.npz"

    @property
    def tokenizer_filename(self) -> str:
        return f"{self.name}.tokenizer.json.gz"

    @property
    def files(self) -> list[str]:
        return [self.model_filename, self.tokenizer_filename]

    def _load_network(self) -> nt.Network:
        with np.load(cached_path(self.model_filename)) as weights:
            return self.Network(load_weights(weights), **self.NetworkArgs)

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            from tokenizers import Tokenizer

            with gzip.open(cached_path(self.tokenizer_filename)) as f:
                tokenizer = Tokenizer.from_buffer(f.read())
            tokenizer.no_padding()
            if self.MaxTokens is None:
                tokenizer.no_truncation()
            else:
                tokenizer.enable_truncation(max_length=self.MaxTokens)
            self._tokenizer = tokenizer
        return self._tokenizer

    def tokenize(self, texts: Sequence[str]) -> list:
        return self.tokenizer.encode_batch([self.prompt + t for t in texts])

    def cache_key(self, text: str) -> str:
        key = f"q4\n{self.MaxTokens}\n{self.prompt}{text}"
        return hashlib.md5(key.encode("utf-8", "replace")).hexdigest()

    def embed(
        self, texts: Sequence[str], callback: Callable[[float], None] = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Embed texts.

        Returns:
            Embeddings (L2-normalized) and a boolean array marking documents
            that were truncated to `MaxTokens` tokens.
        """
        from Orange.misc.utils.embedder_utils import EmbedderCache

        callback = callback or (lambda _: None)
        encodings = self.tokenize(texts)
        truncated = np.array([len(e.overflowing) > 0 for e in encodings], bool)
        cache = EmbedderCache(self.name)
        keys = [self.cache_key(t) for t in texts]
        embeddings = [cache.get_cached_result_or_none(k) for k in keys]
        todo = [i for i, e in enumerate(embeddings) if e is None]
        todo.sort(key=lambda i: len(encodings[i].ids), reverse=True)
        callback(0)
        if todo:
            batches = self._batches(todo, encodings)
            for batch, embs in self._embed_batches(batches, encodings, callback):
                for i, emb in zip(batch, embs):
                    embeddings[i] = emb
                    cache.add(keys[i], emb)
            cache.persist_cache()
        callback(1)
        if not embeddings:
            return np.empty((0, 0), dtype=np.float32), truncated
        return np.vstack(embeddings), truncated

    def _batches(self, indices: list[int], encodings) -> list[list[int]]:
        """
        Split indices, sorted by length, into batches of documents with the
        same length.
        """
        batches = []
        for length, group in groupby(indices, key=lambda i: len(encodings[i].ids)):
            group = list(group)
            size = max(1, min(self.BatchSize, self.BatchTokens // max(length, 1)))
            batches += [group[i : i + size] for i in range(0, len(group), size)]
        return batches

    def _embed_batches(
        self, batches: list[list[int]], encodings, callback: Callable[[float], None]
    ) -> Iterator[tuple[list[int], np.ndarray]]:
        """Compute batches in parallel; yield them as they are completed."""
        network = self._load_network()

        def embed(batch):
            return self._embed_batch(network, [encodings[i].ids for i in batch])

        total = sum(len(encodings[i].ids) for batch in batches for i in batch)
        done = 0
        cpus = os.cpu_count() or 1
        threads = min(self.MaxThreads, cpus, len(batches))
        # Threads running in parallel must not compete with threads of BLAS.
        # OpenBLAS built with OpenMP (conda-forge) can hang if multithreaded
        # functions are called in parallel, and the limit for OpenMP is valid
        # only in the thread that sets it, so it is also set in each worker.
        # The outer limit restores the number of threads at the end.
        limit = cpus if threads == 1 else 1
        with threadpool_limits(limit, user_api="blas"), \
                ThreadPoolExecutor(
                    threads, initializer=threadpool_limits, initargs=(limit,)
                ) as executor:
            futures = {executor.submit(embed, batch): batch for batch in batches}
            try:
                for future in as_completed(futures):
                    batch = futures[future]
                    yield batch, future.result()
                    done += sum(len(encodings[i].ids) for i in batch)
                    callback(done / max(total, 1))  # raises an exception to cancel
            finally:
                executor.shutdown(wait=True, cancel_futures=True)

    def _embed_batch(self, network: nt.Network, ids: list[list[int]]) -> np.ndarray:
        hidden = network(np.array(ids))
        if self.Pooling == "cls":
            embeddings = hidden[:, 0]
        elif self.Pooling == "last":
            embeddings = hidden[:, -1]
        else:
            embeddings = hidden.mean(axis=1)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        return embeddings / np.maximum(norms, 1e-12)

    # Conversion; requires torch, safetensors and huggingface_hub

    @staticmethod
    def _hf_weights(repo: str, filename: str) -> dict:
        """Load weights from a file in the Hugging Face Hub."""
        import torch
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        path = hf_hub_download(repo, filename)
        if filename.endswith(".safetensors"):
            return load_file(path)
        return torch.load(path, map_location="cpu", weights_only=True)

    @classmethod
    def _source_weights(cls) -> dict:
        return cls._hf_weights(cls.HFSource, cls.WeightsFile)

    def convert_from_hf(self):
        """Convert the model from the Hugging Face Hub to the local cache."""
        from huggingface_hub import hf_hub_download

        weights = {
            name: weight.float().numpy()
            for name, weight in self._source_weights().items()
            if not name.startswith("pooler.") and not name.endswith("position_ids")
        }
        with open(hf_hub_download(self.HFSource, "tokenizer.json"), "rb") as f:
            tokenizer = f.read()
        self.save(weights, tokenizer)

    def save(self, weights: dict[str, np.ndarray], tokenizer: bytes):
        """Store the model in the local cache, with weights in 4 bits"""
        with atomic_update(cached_path(self.model_filename)) as f:
            np.savez(f, **quantize_weights(weights))
        with atomic_update(cached_path(self.tokenizer_filename)) as f:
            f.write(gzip.compress(tokenizer, mtime=0))


#: Suggestions for models that follow instructions in natural language. Their
#: authors recommend instructions for queries, but not for documents.
INSTRUCTIONS = {
    "None": "",
    "Similar meaning": "Retrieve semantically similar text",
    "Topic": "Identify the topic or theme of the given text",
    "Associated words":
        "Identify objects, places and activities associated with the word",
}


class Harrier(TransformerModel):
    name = "harrier-oss-v1-270m"
    HFSource = "microsoft/harrier-oss-v1-270m"
    Network = nt.Gemma3
    NetworkArgs = {"heads": 4, "kv_heads": 1}
    Pooling = "last"
    Instructions = INSTRUCTIONS
    PromptTemplate = "Instruct: {}\nQuery: "
    CustomInstructions = True
    MaxTokens = 2048


class MiniLM(TransformerModel):
    name = "all-MiniLM-L6-v2"
    HFSource = "sentence-transformers/all-MiniLM-L6-v2"
    Network = nt.Bert
    NetworkArgs = {"heads": 12}
    Pooling = "mean"
    MaxTokens = 256


class E5Small(TransformerModel):
    name = "multilingual-e5-small"
    HFSource = "intfloat/multilingual-e5-small"
    Network = nt.Bert
    NetworkArgs = {"heads": 12}
    Pooling = "mean"
    Instructions = {"Similarity": "query"}  # recommended for symmetric tasks
    PromptTemplate = "{}: "
    MaxTokens = 512


class Nomic(TransformerModel):
    name = "nomic-embed-text-v1.5"
    HFSource = "nomic-ai/nomic-embed-text-v1.5"
    Network = nt.NomicBert
    NetworkArgs = {"heads": 12}
    Pooling = "mean"
    Instructions = {
        "Clustering": "clustering", "Classification": "classification"
    }
    PromptTemplate = "{}: "
    MaxTokens = 4096


class BGEM3(TransformerModel):
    name = "bge-m3"
    HFSource = "BAAI/bge-m3"
    WeightsFile = "pytorch_model.bin"
    Network = nt.Bert
    NetworkArgs = {"heads": 16, "eps": 1e-5, "first_position": 2}
    Pooling = "cls"
    MaxTokens = 2048


class Qwen3(TransformerModel):
    name = "Qwen3-Embedding-0.6B"
    HFSource = "Qwen/Qwen3-Embedding-0.6B"
    Network = nt.Qwen3
    NetworkArgs = {"heads": 16, "kv_heads": 8}
    Pooling = "last"
    Instructions = INSTRUCTIONS
    PromptTemplate = "Instruct: {}\nQuery:"
    CustomInstructions = True
    MaxTokens = 2048


class SPECTER2(TransformerModel):
    """SPECTER2 base model with the proximity adapter"""
    name = "specter2"
    HFSource = "allenai/specter2_base"
    WeightsFile = "pytorch_model.bin"
    AdapterSource = "allenai/specter2"
    Network = nt.Bert
    NetworkArgs = {"heads": 12}
    Pooling = "cls"
    MaxTokens = 512

    @classmethod
    def _source_weights(cls) -> dict:
        weights = super()._source_weights()
        adapter = cls._hf_weights(cls.AdapterSource, "pytorch_adapter.bin")
        for name, weight in adapter.items():
            # bert.encoder.layer.0.output.adapters.[PRX].adapter_down.0.weight
            name = name.removeprefix("bert.").replace("adapter_down.0.", "adapter_down.")
            layer, _, name = name.partition(".output.adapters.[PRX].")
            weights[f"{layer}.{name}"] = weight
        return weights


class SBERT(TransformerModel):
    """The model behind the former server-side Multilingual SBERT embedder"""
    name = "paraphrase-multilingual-MiniLM-L12-v2"
    HFSource = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    Network = nt.Bert
    NetworkArgs = {"heads": 12}
    Pooling = "mean"
    MaxTokens = 128  # as on the server


class Potion(TransformerModel):
    """
    Static embeddings of tokens (Model2Vec), distilled from a transformer. An
    embedding is a normalized mean of vectors of tokens, without any network.
    """
    name = "potion-base-8M"
    HFSource = "minishlab/potion-base-8M"
    Network = nt.StaticEmbeddings
    NetworkArgs = {}
    Pooling = "mean"
    MaxTokens = None

    @classmethod
    def _source_weights(cls) -> dict:
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(hf_hub_download(cls.HFSource, "tokenizer.json"))
        weights = super()._source_weights()
        # The original model skips these tokens. Since embeddings are
        # normalized, using zero vectors gives the same result.
        for token in ("[UNK]", "[CLS]", "[SEP]"):
            weights["embeddings"][tokenizer.token_to_id(token)] = 0
        return weights

    def save(self, weights, tokenizer):
        from tokenizers import Tokenizer
        from tokenizers.processors import TemplateProcessing

        # The original tokenizer adds [CLS] and [SEP] with their ids from
        # another vocabulary, which here belong to ordinary tokens
        tokenizer = Tokenizer.from_buffer(tokenizer)
        tokenizer.post_processor = TemplateProcessing(
            single="[CLS] $A [SEP]",
            special_tokens=[
                (token, tokenizer.token_to_id(token)) for token in ("[CLS]", "[SEP]")
            ],
        )
        super().save(weights, tokenizer.to_str().encode("utf-8"))


class WordVectors(LocalModel):
    """
    Word vectors for a language. A document embedding aggregates vectors of its
    tokens; tokens not in the vocabulary (also in lowercase) are ignored.
    """
    #: Prefix of file names
    Prefix: ClassVar[str]
    #: Languages whose words are in the files of another language
    LanguageAliases: ClassVar[dict[str, str]] = {}
    #: Languages offered in the widget for which there are no vectors
    MissingLanguages: ClassVar[tuple[str, ...]] = ()
    Dim = 300
    Aggregators = {"Mean": np.mean, "Sum": np.sum, "Max": np.max, "Min": np.min}

    def __init__(self, language: str):
        self.language = language
        file_language = self.LanguageAliases.get(language, language)
        self.name = f"{self.Prefix}-{file_language}"
        self._vocabulary = None
        self._vectors = None

    @property
    def filename(self) -> str:
        return f"{self.name}-q4.npz"

    @property
    def files(self) -> list[str]:
        return [self.filename]

    def _load(self):
        if self._vectors is None:
            with np.load(cached_path(self.filename)) as arrays:
                arrays = load_weights(arrays)
            words = gzip.decompress(arrays["vocabulary"]).decode("utf-8").split("\n")
            self._vocabulary = {w: i for i, w in enumerate(words)}
            self._vectors = arrays["vectors"]

    def embed(
        self,
        documents: Sequence[Sequence[str]],
        aggregator: str = "Mean",
        callback: Callable[[float], None] = None,
    ) -> list[np.ndarray | None]:
        """
        Embed tokenized documents; return None for documents without any
        known token.
        """
        callback = callback or (lambda _: None)
        self._load()
        aggregate = self.Aggregators[aggregator]
        vocabulary, vectors = self._vocabulary, self._vectors
        embeddings = []
        for i, tokens in enumerate(documents):
            indices = [
                j
                for j in (vocabulary.get(t, vocabulary.get(t.lower())) for t in tokens)
                if j is not None
            ]
            if indices:
                vecs = vectors[indices]
                embeddings.append(aggregate(vecs, axis=0))
            else:
                embeddings.append(None)
            if i % 1000 == 0:
                callback(i / len(documents))
        callback(1)
        return embeddings

    def save(self, words: list[str], vectors: np.ndarray):
        vocabulary = gzip.compress("\n".join(words).encode("utf-8"), mtime=0)
        with atomic_update(cached_path(self.filename)) as f:
            np.savez(
                f,
                vocabulary=np.frombuffer(vocabulary, dtype=np.uint8),
                **quantize_weights({"vectors": vectors}),
            )


class FastTextModel(WordVectors):
    """
    Common Crawl fastText word vectors (Grave et al., 2018), reduced to the
    `VocabularySize` most frequent words
    """
    Prefix = "fasttext"
    VocabularySize = 200_000
    SourceURL = (
        "https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.{}.300.vec.gz"
    )

    def convert_from_source(self):
        """
        Convert the most frequent words of Common Crawl vectors (the file is
        sorted by frequency, so only its beginning is downloaded).
        """
        url = self.SourceURL.format(self.language)
        words, vectors = [], np.empty((self.VocabularySize, self.Dim), np.float16)
        with requests.get(url, stream=True) as r:
            r.raise_for_status()
            r.raw.decode_content = True
            lines = io.TextIOWrapper(
                gzip.GzipFile(fileobj=r.raw), encoding="utf-8", newline="\n"
            )
            next(lines)  # header: number of words and dimension
            for line in lines:
                if len(words) == self.VocabularySize:
                    break
                parts = line.rstrip("\n").rstrip(" ").rsplit(" ", self.Dim)
                if len(parts) != self.Dim + 1 or not parts[0] or "\n" in parts[0]:
                    continue
                vectors[len(words)] = np.array(parts[1:], dtype=np.float32)
                words.append(parts[0])
        self.save(words, vectors[: len(words)])


class NumberbatchModel(WordVectors):
    """
    ConceptNet Numberbatch 19.08 word vectors (Speer et al., 2017), which
    combine distributional semantics with a knowledge graph. Vectors of
    different languages are in the same space. Phrases are omitted.
    """
    Prefix = "numberbatch"
    # ConceptNet joins Indonesian with Malay, and both Norwegian standards
    LanguageAliases = {"id": "ms", "nn": "no"}
    MissingLanguages = ("bn", "ne", "tg")
    SourceURL = (
        "https://conceptnet.s3.amazonaws.com/downloads/2019/numberbatch/"
        "numberbatch-19.08.txt.gz"
    )

    @classmethod
    def convert_from_source(cls, languages: Sequence[str]):
        """
        Convert vectors for given languages; all are in one (3 GB) file, with
        lines such as "/c/en/word 0.1 0.2 ...".
        """
        found = {language: ([], []) for language in languages}
        with requests.get(cls.SourceURL, stream=True) as r:
            r.raise_for_status()
            lines = gzip.GzipFile(fileobj=r.raw)
            next(lines)  # header: number of words and dimension
            for line in lines:
                uri, _, values = line.partition(b" ")
                _, _, language, word = uri.decode("utf-8").split("/", 3)
                if language in found and "_" not in word:
                    words, vectors = found[language]
                    words.append(word)
                    vectors.append(np.array(values.split(), dtype=np.float16))
        for language, (words, vectors) in found.items():
            cls(language).save(words, np.array(vectors))
