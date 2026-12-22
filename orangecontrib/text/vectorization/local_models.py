"""
Local text embedding models.

Transformer models are converted from Hugging Face to ONNX models with float16
weights (`TransformerModel.convert_from_hf`); fastText models are reduced to the
most frequent words of Common Crawl vectors (`FastTextModel.convert_from_source`).
Like Image Analytics' embedders, converted models are downloaded from a Hugging
Face repository (`HF_REPO_ID`) on first use and stored in Orange's data
directory. Inference runs in a subprocess (see `onnx_worker.py`).

The module avoids top-level imports of Orange so that models can be converted
in an environment without Orange (load the file with importlib).
"""
from __future__ import annotations

import gzip
import hashlib
import io
import multiprocessing
import os
import runpy
import shutil
import tempfile
from contextlib import contextmanager
from typing import Callable, ClassVar, Sequence

import filelock
import numpy as np
import requests

HF_REPO_ID = "orange-data-mining/text-embedders"
HF_URL = "https://huggingface.co/{repo}/resolve/main/{filename}"
WORKER_PATH = os.path.join(os.path.dirname(__file__), "onnx_worker.py")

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


class ORTSession:
    """
    ONNX Runtime session running in a subprocess.

    The subprocess executes `onnx_worker.py` by path, so it does not import
    Orange or PyQt; see onnx_worker.py for the reason.
    """

    def __init__(self, model_path: str):
        self.model_path = model_path
        self._conn = None
        self._process = None

    def __enter__(self):
        context = multiprocessing.get_context("spawn")
        self._conn, child_conn = context.Pipe()
        self._process = context.Process(
            target=runpy.run_path,
            args=(WORKER_PATH,),
            kwargs={
                "init_globals": {"conn": child_conn, "model_path": self.model_path},
                "run_name": "__orange_text_onnx_worker__",
            },
            name="orange-text-onnx",
            daemon=True,
        )
        self._process.start()
        child_conn.close()
        try:
            self._receive()
        except BaseException:
            self._stop(wait=False)
            raise
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self._stop(wait=exc_type is None)

    def run(self, inputs: dict[str, np.ndarray]) -> np.ndarray:
        self._conn.send(inputs)
        return self._receive()

    def _receive(self):
        try:
            status, value = self._conn.recv()
        except EOFError:
            raise RuntimeError("Embedding process ended unexpectedly.") from None
        if status == "error":
            raise RuntimeError(value)
        return value

    def _stop(self, wait: bool):
        if self._process is None:
            return
        if wait:
            try:
                self._conn.send(None)
            except OSError:
                pass
            self._process.join(timeout=5)
        if self._process.is_alive():
            self._process.terminate()
            self._process.join()
        self._conn.close()
        self._process = self._conn = None


def _float16_weights(model):
    """
    Store float32 weights of an ONNX model as float16 and cast them back to
    float32 in the graph. This halves the file size while computation stays
    in float32 (float16 computation overflows in some models, e.g. Gemma).
    """
    from onnx import TensorProto, helper, numpy_helper

    initializers, casts = [], []
    for init in model.graph.initializer:
        if init.data_type == TensorProto.FLOAT and np.prod(init.dims) >= 1024:
            weights = numpy_helper.to_array(init).astype(np.float16)
            initializers.append(numpy_helper.from_array(weights, init.name + "_f16"))
            casts.append(
                helper.make_node(
                    "Cast", [init.name + "_f16"], [init.name], to=TensorProto.FLOAT
                )
            )
        else:
            initializers.append(init)
    del model.graph.initializer[:]
    model.graph.initializer.extend(initializers)
    nodes = list(model.graph.node)
    del model.graph.node[:]
    model.graph.node.extend(casts + nodes)
    return model


class TransformerModel(LocalModel):
    """
    A transformer (sentence embedding) model, exported to ONNX together with
    the pooling of token embeddings. Inputs are `input_ids` and
    `attention_mask` (right-padded); the output is the document embedding,
    which `embed` L2-normalizes.
    """

    #: Hugging Face model id of the original model
    HFSource: ClassVar[str]
    #: Hugging Face model id of the tokenizer (default: `HFSource`)
    TokenizerSource: ClassVar[str | None] = None
    #: Pooling of token embeddings: "mean", "cls" or "last"
    Pooling: ClassVar[str]
    #: Prompt prepended to each document; chosen for symmetric tasks
    #: (clustering, classification, similarity), not for retrieval
    Prompt: ClassVar[str] = ""
    #: Documents are truncated to this number of tokens (prompt included);
    #: for long-context models it is below the model's limit to bound time
    #: and memory on CPU
    MaxTokens: ClassVar[int]
    TrustRemoteCode: ClassVar[bool] = False

    #: Batches are limited by the number of (padded) tokens and documents
    BatchTokens = 8192
    BatchSize = 32

    def __init__(self):
        self._tokenizer = None
        self._session: ORTSession | None = None

    @property
    def model_filename(self) -> str:
        return f"{self.name}-f16.onnx"

    @property
    def tokenizer_filename(self) -> str:
        return f"{self.name}.tokenizer.json"

    @property
    def files(self) -> list[str]:
        return [self.model_filename, self.tokenizer_filename]

    def __enter__(self):
        self._session = ORTSession(cached_path(self.model_filename)).__enter__()
        return self

    def __exit__(self, *exc_info):
        session, self._session = self._session, None
        if session is not None:
            session.__exit__(*exc_info)

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            from tokenizers import Tokenizer

            tokenizer = Tokenizer.from_file(cached_path(self.tokenizer_filename))
            tokenizer.no_padding()
            tokenizer.enable_truncation(max_length=self.MaxTokens)
            self._tokenizer = tokenizer
        return self._tokenizer

    def tokenize(self, texts: Sequence[str]) -> list:
        return self.tokenizer.encode_batch([self.Prompt + t for t in texts])

    def cache_key(self, text: str) -> str:
        key = f"{self.MaxTokens}\n{self.Prompt}{text}"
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
        total = sum(len(encodings[i].ids) for i in todo)
        done = 0
        callback(0)
        if todo:
            with self:
                for batch in self._batches(todo, encodings):
                    for i, emb in zip(batch, self._embed_batch(batch, encodings)):
                        embeddings[i] = emb
                        cache.add(keys[i], emb)
                    done += sum(len(encodings[i].ids) for i in batch)
                    callback(done / total)
            cache.persist_cache()
        callback(1)
        if not embeddings:
            return np.empty((0, 0), dtype=np.float32), truncated
        return np.vstack(embeddings), truncated

    def _batches(self, indices: list[int], encodings) -> list[list[int]]:
        """Split indices, sorted by decreasing length, into batches."""
        batches, batch = [], []
        for i in indices:
            if batch and (
                len(batch) == self.BatchSize
                # first in batch is the longest
                or (len(batch) + 1) * len(encodings[batch[0]].ids) > self.BatchTokens
            ):
                batches.append(batch)
                batch = []
            batch.append(i)
        if batch:
            batches.append(batch)
        return batches

    def _embed_batch(self, batch: list[int], encodings) -> np.ndarray:
        length = max(len(encodings[i].ids) for i in batch)
        input_ids = np.zeros((len(batch), length), dtype=np.int64)
        attention_mask = np.zeros((len(batch), length), dtype=np.int64)
        for row, i in enumerate(batch):
            ids = encodings[i].ids
            input_ids[row, : len(ids)] = ids
            attention_mask[row, : len(ids)] = 1
        embeddings = self._session.run(
            {"input_ids": input_ids, "attention_mask": attention_mask}
        ).astype(np.float32)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        return embeddings / np.maximum(norms, 1e-12)

    # Conversion; requires torch, transformers, onnx and onnxscript

    @classmethod
    def _load_torch_model(cls):
        import torch
        from transformers import AutoModel

        return AutoModel.from_pretrained(
            cls.HFSource, dtype=torch.float32, trust_remote_code=cls.TrustRemoteCode
        )

    @classmethod
    def _export_kwargs(cls) -> dict:
        return {"dynamo": True}

    def convert_from_hf(self):
        """Convert the model from the Hugging Face Hub to the local cache."""
        import onnx
        import torch
        from huggingface_hub import hf_hub_download

        pooling = self.Pooling

        class Pooled(torch.nn.Module):
            def __init__(self, model):
                super().__init__()
                self.model = model

            def forward(self, input_ids, attention_mask):
                hidden = self.model(
                    input_ids=input_ids, attention_mask=attention_mask
                ).last_hidden_state
                if pooling == "cls":
                    return hidden[:, 0]
                if pooling == "last":  # inputs are right-padded
                    last = attention_mask.sum(dim=1) - 1
                    return hidden[torch.arange(hidden.shape[0]), last]
                mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
                return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)

        model = Pooled(self._load_torch_model().eval())
        input_ids = torch.randint(5, 1000, (2, 16))
        attention_mask = torch.ones_like(input_ids)
        attention_mask[1, 10:] = 0
        export_kwargs = self._export_kwargs()
        if export_kwargs["dynamo"]:
            batch, seq = torch.export.Dim("batch"), torch.export.Dim("seq")
            shapes = {"dynamic_shapes": {
                "input_ids": {0: batch, 1: seq},
                "attention_mask": {0: batch, 1: seq},
            }, "external_data": True}
        else:
            shapes = {"dynamic_axes": {
                "input_ids": {0: "batch", 1: "seq"},
                "attention_mask": {0: "batch", 1: "seq"},
                "sentence_embedding": {0: "batch"},
            }}
        with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
            tmp_path = os.path.join(tmp, "model.onnx")
            torch.onnx.export(
                model,
                (input_ids, attention_mask),
                tmp_path,
                input_names=["input_ids", "attention_mask"],
                output_names=["sentence_embedding"],
                **export_kwargs,
                **shapes,
            )
            onnx_model = _float16_weights(
                onnx.load(tmp_path, load_external_data=True)
            )
        path = cached_path(self.model_filename)
        with atomic_update(path) as f:
            f.write(onnx_model.SerializeToString())
        tokenizer = hf_hub_download(
            self.TokenizerSource or self.HFSource, "tokenizer.json"
        )
        with atomic_update(cached_path(self.tokenizer_filename)) as f, \
                open(tokenizer, "rb") as src:
            shutil.copyfileobj(src, f)


class Harrier(TransformerModel):
    name = "harrier-oss-v1-270m"
    HFSource = "microsoft/harrier-oss-v1-270m"
    Pooling = "last"
    Prompt = "Instruct: Retrieve semantically similar text\nQuery: "
    MaxTokens = 2048


class MiniLM(TransformerModel):
    name = "all-MiniLM-L6-v2"
    HFSource = "sentence-transformers/all-MiniLM-L6-v2"
    Pooling = "mean"
    MaxTokens = 256


class E5Small(TransformerModel):
    name = "multilingual-e5-small"
    HFSource = "intfloat/multilingual-e5-small"
    Pooling = "mean"
    Prompt = "query: "  # recommended for symmetric tasks
    MaxTokens = 512


class Nomic(TransformerModel):
    name = "nomic-embed-text-v1.5"
    HFSource = "nomic-ai/nomic-embed-text-v1.5"
    Pooling = "mean"
    Prompt = "clustering: "
    MaxTokens = 4096
    TrustRemoteCode = True


class BGEM3(TransformerModel):
    name = "bge-m3"
    HFSource = "BAAI/bge-m3"
    Pooling = "cls"
    MaxTokens = 2048
    BatchTokens = 4096


class Qwen3(TransformerModel):
    name = "Qwen3-Embedding-0.6B"
    HFSource = "Qwen/Qwen3-Embedding-0.6B"
    Pooling = "last"
    Prompt = "Instruct: Retrieve semantically similar text\nQuery:"
    MaxTokens = 2048
    BatchTokens = 4096


class SPECTER2(TransformerModel):
    """
    SPECTER2 base model with the proximity adapter. Conversion requires
    the `adapters` package, which does not support transformers 5.
    """
    name = "specter2"
    HFSource = "allenai/specter2"
    TokenizerSource = "allenai/specter2_base"
    Pooling = "cls"
    MaxTokens = 512

    @classmethod
    def _load_torch_model(cls):
        from adapters import AutoAdapterModel

        model = AutoAdapterModel.from_pretrained("allenai/specter2_base")
        model.load_adapter(
            "allenai/specter2", source="hf", load_as="specter2", set_active=True
        )
        return model

    @classmethod
    def _export_kwargs(cls) -> dict:
        return {"dynamo": False}


class SBERT(TransformerModel):
    """The model behind the former server-side Multilingual SBERT embedder"""
    name = "paraphrase-multilingual-MiniLM-L12-v2"
    HFSource = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    Pooling = "mean"
    MaxTokens = 128  # as on the server


class FastTextModel(LocalModel):
    """
    Common Crawl fastText word vectors (Grave et al., 2018), reduced to the
    `VocabularySize` most frequent words. A document embedding aggregates
    vectors of its tokens; tokens not in the vocabulary (also in lowercase)
    are ignored.
    """
    VocabularySize = 200_000
    Dim = 300
    SourceURL = (
        "https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.{}.300.vec.gz"
    )
    Aggregators = {"Mean": np.mean, "Sum": np.sum, "Max": np.max, "Min": np.min}

    def __init__(self, language: str):
        self.language = language
        self.name = f"fasttext-{language}"
        self._vocabulary = None
        self._vectors = None

    @property
    def vectors_filename(self) -> str:
        return f"{self.name}-f16.npy"

    @property
    def vocabulary_filename(self) -> str:
        return f"{self.name}.vocab.txt"

    @property
    def files(self) -> list[str]:
        return [self.vectors_filename, self.vocabulary_filename]

    def _load(self):
        if self._vectors is None:
            with open(cached_path(self.vocabulary_filename), encoding="utf-8") as f:
                words = f.read().split("\n")
            self._vocabulary = {w: i for i, w in enumerate(words)}
            self._vectors = np.load(cached_path(self.vectors_filename))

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
                vecs = vectors[indices].astype(np.float32)
                embeddings.append(aggregate(vecs, axis=0))
            else:
                embeddings.append(None)
            if i % 1000 == 0:
                callback(i / len(documents))
        callback(1)
        return embeddings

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
        vectors = vectors[: len(words)]
        with atomic_update(cached_path(self.vectors_filename)) as f:
            np.save(f, vectors)
        with atomic_update(
            cached_path(self.vocabulary_filename), "w", encoding="utf-8", newline=""
        ) as f:
            f.write("\n".join(words))
