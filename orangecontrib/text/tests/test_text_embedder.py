import gzip
import io
import os
import pickle
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from Orange.data import Domain, StringVariable, Table
from threadpoolctl import threadpool_info

from orangecontrib.text import Corpus
from orangecontrib.text.vectorization import local_models as lm
from orangecontrib.text.vectorization import numpy_transformers as nt
from orangecontrib.text.vectorization.quantization import (
    QuantizedMatrix,
    load_weights,
    quantize_weights,
)
from orangecontrib.text.vectorization.text_embedder import MODELS, TextEmbedder


class OneHotNetwork:
    """Network whose hidden states are one-hot encoded token ids"""
    def __call__(self, ids):
        return np.eye(4, dtype=np.float32)[ids]


BERT_SHAPES = {
    "embeddings.word_embeddings.weight": (20, 8),
    "embeddings.position_embeddings.weight": (600, 8),
    "embeddings.token_type_embeddings.weight": (2, 8),
    "embeddings.LayerNorm.weight": (8,),
    "embeddings.LayerNorm.bias": (8,),
}
for _i in range(2):
    for _name, _out, _in in (
        ("attention.self.query", 8, 8), ("attention.self.key", 8, 8),
        ("attention.self.value", 8, 8), ("attention.output.dense", 8, 8),
        ("intermediate.dense", 16, 8), ("output.dense", 8, 16),
    ):
        BERT_SHAPES[f"encoder.layer.{_i}.{_name}.weight"] = (_out, _in)
        BERT_SHAPES[f"encoder.layer.{_i}.{_name}.bias"] = (_out,)
    for _name in ("attention.output.LayerNorm", "output.LayerNorm"):
        BERT_SHAPES[f"encoder.layer.{_i}.{_name}.weight"] = (8,)
        BERT_SHAPES[f"encoder.layer.{_i}.{_name}.bias"] = (8,)

DECODER_SHAPES = {"embed_tokens.weight": (20, 8), "norm.weight": (8,)}
for _i in range(2):
    for _name, _shape in (
        ("self_attn.q_proj", (16, 8)), ("self_attn.k_proj", (8, 8)),
        ("self_attn.v_proj", (8, 8)), ("self_attn.o_proj", (8, 16)),
        ("self_attn.q_norm", (4,)), ("self_attn.k_norm", (4,)),
        ("mlp.gate_proj", (16, 8)), ("mlp.up_proj", (16, 8)),
        ("mlp.down_proj", (8, 16)), ("input_layernorm", (8,)),
        ("post_attention_layernorm", (8,)), ("pre_feedforward_layernorm", (8,)),
        ("post_feedforward_layernorm", (8,)),
    ):
        DECODER_SHAPES[f"layers.{_i}.{_name}.weight"] = _shape


def random_weights(shapes):
    rng = np.random.default_rng(0)
    return {n: rng.normal(size=s).astype(np.float16) for n, s in shapes.items()}


class Encoding:
    def __init__(self, ids, overflowing=()):
        self.ids = ids
        self.overflowing = list(overflowing)


class TempHubMixin:
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.hub = self._tmp.name
        self._patch = patch.object(
            lm, "cached_path", lambda f: os.path.join(self.hub, f)
        )
        self._patch.start()

    def tearDown(self):
        self._patch.stop()
        self._tmp.cleanup()


class TestTransformerModel(TempHubMixin, unittest.TestCase):
    def test_batches(self):
        model = lm.MiniLM()
        model.BatchTokens = 10
        model.BatchSize = 3
        encodings = [Encoding([0] * n) for n in (12, 5, 4, 4, 4, 1, 1, 1, 1)]
        batches = model._batches(list(range(9)), encodings)
        self.assertEqual([[0], [1], [2, 3], [4], [5, 6, 7], [8]], batches)

    def test_embed(self):
        model = lm.MiniLM()
        tokens = {"a": [0], "b": [1], "c": [2], "d": [3]}

        def tokenize(texts):
            return [
                Encoding([i for w in t.split() for i in tokens[w]][:3],
                         overflowing=[1] if len(t.split()) > 3 else [])
                for t in texts
            ]

        texts = ["a", "a b", "c d c", "a b c d", "d"]
        with patch.object(model, "tokenize", tokenize), \
                patch.object(model, "_load_network", OneHotNetwork), \
                patch("Orange.misc.utils.embedder_utils.EmbedderCache") as cache:
            cache.return_value.get_cached_result_or_none.return_value = None
            embs, truncated = model.embed(texts)
        np.testing.assert_equal([False, False, False, True, False], truncated)
        np.testing.assert_almost_equal(np.linalg.norm(embs, axis=1), 1)
        np.testing.assert_almost_equal(embs[0], [1, 0, 0, 0])
        np.testing.assert_almost_equal(embs[1], [.5 ** .5, .5 ** .5, 0, 0])
        np.testing.assert_almost_equal(embs[3], [3 ** -.5] * 3 + [0])
        np.testing.assert_almost_equal(embs[4], [0, 0, 0, 1])

    def test_pooling(self):
        model = lm.MiniLM()
        for pooling, expected in (
            ("mean", [2 / 5 ** .5, 1 / 5 ** .5, 0, 0]),
            ("cls", [1, 0, 0, 0]),
            ("last", [0, 1, 0, 0]),
        ):
            with patch.object(lm.MiniLM, "Pooling", pooling):
                emb = model._embed_batch(OneHotNetwork(), [[0, 0, 1]])
            np.testing.assert_almost_equal(emb, [expected])

    def test_cancel(self):
        model = lm.MiniLM()
        encodings = [Encoding([0] * n) for n in range(50, 0, -1)]
        callback = Mock(side_effect=InterruptedError)
        with patch.object(model, "_load_network", OneHotNetwork), \
                self.assertRaises(InterruptedError):
            list(model._embed_batches([[i] for i in range(50)], encodings, callback))
        callback.assert_called_once()

    def test_single_blas_thread_in_workers(self):
        # OpenBLAS with OpenMP hangs if multithreaded functions run in parallel
        limits = []

        def embed_batch(*_):
            limits.extend(lib["num_threads"] for lib in threadpool_info())
            return np.zeros((1, 4))

        def threads():
            return [lib["num_threads"] for lib in threadpool_info()]

        before = threads()
        model, encodings = lm.MiniLM(), [Encoding([0])] * 10
        with patch.object(model, "_load_network"), \
                patch.object(model, "_embed_batch", embed_batch), \
                patch.object(lm.os, "cpu_count", return_value=16):
            batches = [[i] for i in range(10)]
            list(model._embed_batches(batches, encodings, lambda _: None))
        self.assertEqual(set(limits), {1})
        self.assertEqual(threads(), before)

    def test_load_network(self):
        model = lm.MiniLM()
        weights = random_weights(BERT_SHAPES)
        model.save(weights, b"")
        with patch.object(lm.MiniLM, "NetworkArgs", {"heads": 2}):
            network = model._load_network()
        self.assertEqual((2, 3, 8), network(np.array([[1, 2, 3], [4, 5, 6]])).shape)

    def test_static_embeddings(self):
        from tokenizers import Tokenizer, models, pre_tokenizers

        model = lm.Potion()
        words = {"[UNK]": 0, "cat": 1, "dog": 2, "[CLS]": 3, "[SEP]": 4}
        tokenizer = Tokenizer(models.WordLevel(words, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        vectors = np.array([[0, 0], [2, 0], [0, 2], [0, 0], [0, 0]], np.float32)
        model.save({"embeddings": vectors}, tokenizer.to_str().encode("utf-8"))
        texts = ["cat " * 5000, "dog abc cat", "abc", ""]
        with patch("Orange.misc.utils.embedder_utils.EmbedderCache") as cache:
            cache.return_value.get_cached_result_or_none.return_value = None
            embs, truncated = model.embed(texts)
        np.testing.assert_almost_equal(
            embs, [[1, 0], [.5 ** .5, .5 ** .5], [0, 0], [0, 0]]
        )
        self.assertFalse(truncated.any())

    def test_cache_key(self):
        model = lm.E5Small()
        self.assertNotEqual(model.cache_key("a"), lm.MiniLM().cache_key("b"))
        self.assertEqual(model.cache_key("a"), lm.E5Small().cache_key("a"))

    def test_prompt(self):
        # changing these prompts would change embeddings in existing workflows
        similar = "Instruct: Retrieve semantically similar text\nQuery:"
        for model, prompt in (
            (lm.Harrier, ""), (lm.Qwen3, ""),
            (lm.E5Small, "query: "), (lm.Nomic, "clustering: "),
            (lm.MiniLM, ""), (lm.BGEM3, ""),
        ):
            self.assertEqual(prompt, model().prompt)
        text = lm.INSTRUCTIONS["Similar meaning"]
        self.assertEqual(similar + " ", lm.Harrier(text).prompt)
        self.assertEqual(similar, lm.Qwen3(text).prompt)
        self.assertEqual("Instruct: Abc\nQuery: ", lm.Harrier("Abc").prompt)
        self.assertEqual("classification: ", lm.Nomic("classification").prompt)
        self.assertRaises(ValueError, lm.Nomic, "Abc")
        self.assertNotEqual(
            lm.Harrier().cache_key("a"), lm.Harrier("Abc").cache_key("a")
        )


class TestQuantization(unittest.TestCase):
    def test_quantized_matrix(self):
        x = np.random.default_rng(0).normal(size=(50, 96)).astype(np.float32)
        x[3] = 0
        x[4, :32] = 0
        matrix = QuantizedMatrix.from_array(x, chunk=20)
        self.assertEqual((50, 96), matrix.shape)
        self.assertEqual((50, 48), matrix.codes.shape)
        self.assertEqual((50, 3), matrix.scales.shape)
        restored = matrix[:]
        self.assertEqual(np.float32, restored.dtype)
        self.assertLess(((restored - x) ** 2).mean(), 0.01)
        np.testing.assert_equal(restored[3], 0)
        np.testing.assert_equal(restored[4, :32], 0)
        np.testing.assert_equal(matrix[np.array([7, 3, 7])], restored[[7, 3, 7]])

    def test_block_size(self):
        for columns, blocks in ((300, 10), (48, 2), (6, 1), (64, 2)):
            matrix = QuantizedMatrix.from_array(np.ones((2, columns)))
            self.assertEqual((2, blocks), matrix.scales.shape)
            np.testing.assert_allclose(matrix[:], 1, rtol=1e-3)
        self.assertRaises(ValueError, QuantizedMatrix.from_array, np.ones((2, 3)))

    def test_weights(self):
        weights = {"a.weight": np.ones((3, 64)), "a.bias": np.arange(3)}
        arrays = quantize_weights(weights)
        self.assertEqual({"a.weight", "a.weight:scales", "a.bias"}, set(arrays))
        loaded = load_weights(arrays)
        self.assertEqual(set(weights), set(loaded))
        np.testing.assert_allclose(loaded["a.weight"][:], 1, rtol=1e-3)
        np.testing.assert_equal(loaded["a.bias"], [0, 1, 2])


class TestNumpyTransformers(unittest.TestCase):
    def test_activations(self):
        x = np.array([-100, -3, -1, -.1, 0, .1, 1, 3, 100], dtype=np.float32)
        gelu = [-0, -.00405, -.158655, -.0460172, 0, .0539828, .841345, 2.99595, 100]
        silu = [-0, -.142278, -.268941, -.0475021, 0, .0524979, .731059, 2.85772, 100]
        np.testing.assert_allclose(nt.gelu(x), gelu, atol=5e-4)
        np.testing.assert_allclose(nt.gelu_tanh(x), gelu, atol=1e-3)
        np.testing.assert_allclose(nt.silu(x), silu, atol=5e-4)

    def test_attention(self):
        rng = np.random.default_rng(0)
        q, k, v = rng.normal(size=(3, 2, 3, 10, 4)).astype(np.float32)
        for causal in (False, True):
            scores = np.einsum("dhqi,dhki->dhqk", q, k) / 2
            if causal:
                scores[..., np.triu(np.ones((10, 10), bool), 1)] = -np.inf
            scores = np.exp(scores)
            scores /= scores.sum(axis=-1, keepdims=True)
            expected = np.einsum("dhqk,dhki->dqhi", scores, v).reshape(20, 12)
            for block in (3, 5, 256):  # results do not depend on blocks
                with patch.object(nt, "ATTENTION_BLOCK", block):
                    np.testing.assert_allclose(
                        nt.attention(q, k, v, causal), expected, atol=1e-5
                    )

    def test_networks(self):
        ids = np.random.default_rng(0).integers(0, 20, (3, 6))
        bert = nt.Bert(random_weights(BERT_SHAPES), heads=2)
        decoders = [
            network(random_weights(DECODER_SHAPES), heads=4, kv_heads=2)
            for network in (nt.Qwen3, nt.Gemma3)
        ]
        for network in [bert, *decoders]:
            hidden = network(ids)
            self.assertEqual((3, 6, 8), hidden.shape)
            self.assertEqual(np.float32, hidden.dtype)
            # documents in a batch are independent
            np.testing.assert_allclose(network(ids[1:2])[0], hidden[1], atol=1e-4)
            # order of tokens matters
            self.assertFalse(np.allclose(network(ids[:, ::-1])[:, ::-1], hidden))
        for network in decoders:  # tokens do not depend on the following ones
            np.testing.assert_allclose(
                network(ids[:, :4]), network(ids)[:, :4], atol=1e-4
            )

    def test_values(self):
        """
        Computed when embeddings of all models matched those of the original
        implementations.
        """
        decoder = {"heads": 4, "kv_heads": 2}
        for network, shapes, args, expected in (
            (nt.Bert, BERT_SHAPES, {"heads": 2},
             [.177, 3.241, -2.202, .271, .205, 2.369, -.881, -.468]),
            (nt.Qwen3, DECODER_SHAPES, decoder,
             [.123, .162, .785, .096, -.384, .045, -.026, -3.091]),
            (nt.Gemma3, DECODER_SHAPES, decoder,
             [1.746, -.779, -.25, -.499, -.868, -.343, -1.982, -.529]),
        ):
            hidden = network(random_weights(shapes), **args)(np.array([[1, 2, 3]]))
            np.testing.assert_allclose(hidden[0, -1], expected, atol=2e-3)


class TestMatmul(unittest.TestCase):
    def test_matmul_transposed(self):
        rng = np.random.default_rng(0)
        a, b = (rng.normal(size=s).astype(np.float32) for s in ((40, 7), (9, 7)))
        for sgemm in (nt._sgemm, None):
            with patch.object(nt, "_sgemm", sgemm):
                for x, y in ((a, b), (a[::2], b[::-1]), (a[:0], b),
                             (np.asfortranarray(a), np.asfortranarray(b))):
                    result = nt.matmul_transposed(x, y)
                    np.testing.assert_allclose(result, x @ y.T, atol=1e-5)
                    self.assertEqual(np.float32, result.dtype)
                self.assertRaises(ValueError, nt.matmul_transposed, a, b[:, 1:])


class TestNumberbatchModel(TempHubMixin, unittest.TestCase):
    def test_convert_from_source(self):
        def line(uri, value):
            return f"{uri} " + " ".join([str(value)] * 300) + "\n"

        source = "5 300\n" + line("/c/en/dog", 0.5) + line("/c/en/hot_dog", 1) \
            + line("/c/fr/chien", 1) + line("/c/sl/pes", 0.25) \
            + line("/c/sl/mačka", 0.75)
        response = Mock(raw=io.BytesIO(gzip.compress(source.encode("utf-8"))))
        with patch.object(lm.requests, "get") as get:
            get.return_value.__enter__.return_value = response
            lm.NumberbatchModel.convert_from_source(["en", "sl"])

        self.assertFalse(lm.NumberbatchModel("fr").is_cached())
        english, slovenian = map(lm.NumberbatchModel, ("en", "sl"))
        self.assertEqual("numberbatch-sl", slovenian.name)
        dog, phrase = english.embed([["Dog"], ["hot_dog"]])
        np.testing.assert_allclose(dog, [0.5] * 300)
        self.assertIsNone(phrase)
        np.testing.assert_allclose(
            slovenian.embed([["pes", "mačka"]])[0], [0.5] * 300, rtol=1e-3
        )

    def test_languages(self):
        self.assertEqual("numberbatch-ms", lm.NumberbatchModel("id").name)
        self.assertEqual("numberbatch-no", lm.NumberbatchModel("nn").name)
        self.assertEqual("fasttext-nn", lm.FastTextModel("nn").name)
        self.assertRaises(ValueError, TextEmbedder("numberbatch", "bn").model)
        TextEmbedder("fasttext", "bn").model()


class TestFastTextModel(TempHubMixin, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.model = lm.FastTextModel("en")
        vectors = np.array([[1, 0], [0, 1], [1, 1]], dtype=np.float16)
        self.model.save(["cat", "dog", "The"], vectors)

    def test_files(self):
        self.assertTrue(self.model.is_cached())
        self.assertFalse(lm.FastTextModel("sl").is_cached())

    def test_embed(self):
        docs = [["cat", "dog"], ["Cat", "unknown"], ["unknown"], [], ["The"]]
        embs = self.model.embed(docs, "Mean")
        np.testing.assert_almost_equal(embs[0], [.5, .5])
        np.testing.assert_almost_equal(embs[1], [1, 0])  # lowercase fallback
        self.assertIsNone(embs[2])
        self.assertIsNone(embs[3])
        np.testing.assert_almost_equal(embs[4], [1, 1])
        np.testing.assert_almost_equal(self.model.embed(docs, "Sum")[0], [1, 1])
        np.testing.assert_almost_equal(self.model.embed(docs, "Max")[0], [1, 1])
        np.testing.assert_almost_equal(self.model.embed(docs, "Min")[0], [0, 0])


class TestTextEmbedder(TempHubMixin, unittest.TestCase):
    def test_models(self):
        for key, info in MODELS.items():
            embedder = TextEmbedder(key, language="en")
            self.assertIsInstance(embedder.model(), lm.LocalModel)
            self.assertTrue(info["description"])
        with self.assertRaises(ValueError):
            TextEmbedder("fasttext", language="xx").model()
        self.assertEqual("sl", TextEmbedder("fasttext").model("sl").language)

    def test_fasttext_transform(self):
        model = lm.FastTextModel("en")
        model.save(["human", "interface"], np.ones((2, 300)))
        corpus = Corpus.from_file("deerwester")
        with self.assertWarns(RuntimeWarning):
            embedded, skipped = TextEmbedder("fasttext").transform(corpus)
        self.assertEqual(len(corpus), len(embedded) + len(skipped))
        self.assertEqual(
            len(corpus.domain.attributes) + 300, len(embedded.domain.attributes)
        )
        self.assertEqual("Skipped documents", skipped.name)
        self.assertTrue(embedded.domain.attributes[-1].attributes["hidden"])

    @staticmethod
    def _corpus(texts, name="text", cls=Corpus):
        domain = Domain([], metas=[StringVariable(name)])
        data = Table.from_list(domain, [[t] for t in texts])
        if cls is Corpus:
            data = Corpus.from_numpy(
                domain, data.X, metas=data.metas, text_features=[domain.metas[0]],
                language="en",
            )
        return data

    @staticmethod
    def _embed(_, texts, callback=None):
        """Dimensions contain lengths of texts"""
        embs = np.array([[len(t)] * 384 for t in texts], dtype=np.float32)
        return embs + np.arange(384), np.zeros(len(texts), dtype=bool)

    def test_apply_domain(self):
        with patch.object(lm.MiniLM, "embed", self._embed), \
                patch.object(lm.MiniLM, "is_cached", return_value=True):
            embedded, _ = TextEmbedder("minilm").transform(self._corpus(["a", "bcd"]))
            domain = pickle.loads(pickle.dumps(embedded.domain))
            expected = self._embed(None, ["ab", "c"])[0]
            for new in (
                self._corpus(["ab", "c"]),
                self._corpus(["ab", "c"], cls=Table),
                self._corpus(["ab", "c"], name="other"),
            ):
                for dom in (embedded.domain, domain):
                    np.testing.assert_equal(new.transform(dom).X, expected)
            # there is no text to embed
            new = self._corpus(["ab", "c"], name="other", cls=Table)
            self.assertTrue(np.all(np.isnan(new.transform(domain).X)))
            self.assertEqual((0, 384), new[:0].transform(domain).X.shape)

    def test_apply_domain_embeds_once(self):
        with patch.object(lm.MiniLM, "embed") as embed, \
                patch.object(lm.MiniLM, "is_cached", return_value=True):
            embed.side_effect = lambda texts, _: self._embed(None, texts)
            embedded, _ = TextEmbedder("minilm").transform(self._corpus(["a"]))
            embed.reset_mock()
            embedded.transform(Domain(embedded.domain.attributes[:5]))
            embed.assert_not_called()
            self._corpus(["ab", "c"]).transform(embedded.domain)
            embed.assert_called_once()

    def test_apply_domain_fasttext(self):
        model = lm.FastTextModel("en")
        vectors = np.repeat([[1], [3]], 300, axis=1).astype(np.float16)
        model.save(["human", "interface"], vectors)
        embedded, _ = TextEmbedder("fasttext").transform(self._corpus(["human"]))
        new = self._corpus(["human interface", "unknown"])
        for data in (new, self._corpus(["human interface", "unknown"], cls=Table)):
            transformed = data.transform(embedded.domain).X
            np.testing.assert_equal(transformed[0], 2)
            self.assertTrue(np.all(np.isnan(transformed[1])))

    def test_equal_features(self):
        """Separately embedded corpora can be compared"""
        def features(embedder, name="text"):
            corpus = self._corpus(["a"], name=name)
            return TextEmbedder(embedder).transform(corpus)[0].domain.attributes

        with patch.object(lm.MiniLM, "embed", self._embed), \
                patch.object(lm.SBERT, "embed", self._embed), \
                patch.object(lm.LocalModel, "is_cached", return_value=True):
            minilm = features("minilm")
            self.assertEqual(minilm, features("minilm", "other"))
            self.assertEqual(hash(minilm), hash(features("minilm", "other")))
            self.assertNotEqual(minilm, features("sbert"))
            self.assertNotEqual(minilm[0], minilm[1])

    def test_instruction(self):
        """Apply Domain uses the same instruction; features differ by it"""
        prompts = []

        def embed(model, texts, callback=None):
            prompts.append(model.prompt)
            return np.ones((len(texts), 640)), np.zeros(len(texts), dtype=bool)

        def features(instruction):
            embedder = TextEmbedder("harrier", instruction=instruction)
            return embedder.transform(self._corpus(["a"]))[0].domain

        with patch.object(lm.Harrier, "embed", embed), \
                patch.object(lm.Harrier, "is_cached", return_value=True):
            domain = features("Abc")
            self._corpus(["b"]).transform(pickle.loads(pickle.dumps(domain)))
            self.assertEqual(["Instruct: Abc\nQuery: "] * 2, prompts)

            self.assertEqual(domain.attributes, features("Abc").attributes)
            self.assertNotEqual(domain.attributes, features(None).attributes)
            default = lm.Harrier.default_instruction()
            self.assertEqual(
                features(default).attributes, features(None).attributes
            )

    def test_token_limit(self):
        for limit, expected in ((None, 2048), (512, 512), (5000, 2048)):
            embedder = TextEmbedder("harrier", token_limit=limit)
            self.assertEqual(expected, embedder.model().MaxTokens)
            self.assertEqual(str(expected), dict(embedder.report())["Max. tokens"])
        self.assertEqual(2048, lm.Harrier.MaxTokens)
        self.assertIsNone(TextEmbedder("potion", token_limit=512).model().MaxTokens)
        self.assertEqual(TextEmbedder("sbert"), TextEmbedder("sbert", token_limit=512))
        self.assertNotEqual(
            TextEmbedder("harrier"), TextEmbedder("harrier", token_limit=512)
        )
        self.assertNotEqual(
            lm.Harrier().cache_key("a"), lm.Harrier(None, 512).cache_key("a")
        )

    def test_report(self):
        self.assertEqual(
            (("Embedder", "Harrier 270M"),
             ("Instruction", "None"),
             ("Max. tokens", "2048")),
            TextEmbedder("harrier").report(),
        )
        self.assertEqual(
            (("Embedder", "Potion 8M"),), TextEmbedder("potion").report()
        )
        self.assertEqual(
            "Slovenian", dict(TextEmbedder("fasttext", "sl").report())["Language"]
        )


if __name__ == "__main__":
    unittest.main()
