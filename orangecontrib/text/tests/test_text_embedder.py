import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from orangecontrib.text import Corpus
from orangecontrib.text.vectorization import local_models as lm
from orangecontrib.text.vectorization.text_embedder import MODELS, TextEmbedder

try:
    import onnx
    from onnx import TensorProto, helper
except ImportError:
    onnx = None


def write_identity_model(path, dims=4):
    """
    ONNX model which mean-pools one-hot embeddings of the first `dims` token
    ids: the embedding of [0, 1] is [.5, .5, 0, 0].
    """
    eye = np.eye(dims, dtype=np.float32)
    graph = helper.make_graph(
        [
            helper.make_node("Gather", ["table", "input_ids"], ["emb"]),
            helper.make_node("Cast", ["attention_mask"], ["maskf"],
                             to=TensorProto.FLOAT),
            helper.make_node("Unsqueeze", ["maskf", "axis2"], ["mask3"]),
            helper.make_node("Mul", ["emb", "mask3"], ["masked"]),
            helper.make_node("ReduceSum", ["masked", "axis1"], ["summed"],
                             keepdims=0),
            helper.make_node("ReduceSum", ["maskf", "axis1"], ["count"],
                             keepdims=1),
            helper.make_node("Div", ["summed", "count"], ["sentence_embedding"]),
        ],
        "identity",
        [
            helper.make_tensor_value_info("input_ids", TensorProto.INT64,
                                          ["b", "l"]),
            helper.make_tensor_value_info("attention_mask", TensorProto.INT64,
                                          ["b", "l"]),
        ],
        [helper.make_tensor_value_info("sentence_embedding", TensorProto.FLOAT,
                                       ["b", dims])],
        [
            helper.make_tensor("table", TensorProto.FLOAT, eye.shape, eye.ravel()),
            helper.make_tensor("axis1", TensorProto.INT64, [1], [1]),
            helper.make_tensor("axis2", TensorProto.INT64, [1], [2]),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, path)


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
        encodings = [Encoding([0] * n) for n in (5, 4, 3, 2, 2, 1, 1, 1, 1)]
        batches = model._batches(list(range(9)), encodings)
        self.assertEqual([[0, 1], [2, 3, 4], [5, 6, 7], [8]], batches)
        for batch in batches:
            self.assertLessEqual(len(batch), model.BatchSize)
            self.assertLessEqual(
                len(batch) * len(encodings[batch[0]].ids), model.BatchTokens
            )

    @unittest.skipIf(onnx is None, "onnx is not installed")
    def test_session(self):
        path = os.path.join(self.hub, "model.onnx")
        write_identity_model(path)
        with lm.ORTSession(path) as session:
            out = session.run({
                "input_ids": np.array([[0, 1], [2, 0]]),
                "attention_mask": np.array([[1, 1], [1, 0]]),
            })
        np.testing.assert_almost_equal(out, [[.5, .5, 0, 0], [0, 0, 1, 0]])

        with self.assertRaises(RuntimeError):
            with lm.ORTSession(os.path.join(self.hub, "missing.onnx")):
                pass

    @unittest.skipIf(onnx is None, "onnx is not installed")
    def test_embed(self):
        model = lm.MiniLM()
        write_identity_model(lm.cached_path(model.model_filename))
        tokens = {"a": [0], "b": [1], "c": [2], "d": [3]}

        def tokenize(texts):
            return [
                Encoding([i for w in t.split() for i in tokens[w]][:3],
                         overflowing=[1] if len(t.split()) > 3 else [])
                for t in texts
            ]

        texts = ["a", "a b", "c d c", "a b c d", "d"]
        with patch.object(model, "tokenize", tokenize), \
                patch("Orange.misc.utils.embedder_utils.EmbedderCache") as cache:
            cache.return_value.get_cached_result_or_none.return_value = None
            embs, truncated = model.embed(texts)
        np.testing.assert_equal([False, False, False, True, False], truncated)
        np.testing.assert_almost_equal(np.linalg.norm(embs, axis=1), 1)
        np.testing.assert_almost_equal(embs[0], [1, 0, 0, 0])
        np.testing.assert_almost_equal(embs[1], [.5 ** .5, .5 ** .5, 0, 0])
        np.testing.assert_almost_equal(embs[3], [3 ** -.5] * 3 + [0])
        np.testing.assert_almost_equal(embs[4], [0, 0, 0, 1])

    def test_cache_key(self):
        model = lm.E5Small()
        self.assertNotEqual(model.cache_key("a"), lm.MiniLM().cache_key("b"))
        self.assertEqual(model.cache_key("a"), lm.E5Small().cache_key("a"))


class TestFastTextModel(TempHubMixin, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.model = lm.FastTextModel("en")
        vectors = np.array([[1, 0], [0, 1], [1, 1]], dtype=np.float16)
        np.save(lm.cached_path(self.model.vectors_filename), vectors)
        with open(lm.cached_path(self.model.vocabulary_filename), "w",
                  encoding="utf-8") as f:
            f.write("cat\ndog\nThe")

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
        np.save(lm.cached_path(model.vectors_filename),
                np.ones((2, 300), dtype=np.float16))
        with open(lm.cached_path(model.vocabulary_filename), "w",
                  encoding="utf-8") as f:
            f.write("human\ninterface")
        corpus = Corpus.from_file("deerwester")
        with self.assertWarns(RuntimeWarning):
            embedded, skipped = TextEmbedder("fasttext").transform(corpus)
        self.assertEqual(len(corpus), len(embedded) + len(skipped))
        self.assertEqual(
            len(corpus.domain.attributes) + 300, len(embedded.domain.attributes)
        )
        self.assertEqual("Skipped documents", skipped.name)
        self.assertTrue(embedded.domain.attributes[-1].attributes["hidden"])

    def test_report(self):
        self.assertEqual(
            (("Embedder", "Harrier 270M"), ("Max. tokens", "2048")),
            TextEmbedder("harrier").report(),
        )
        self.assertEqual(
            "Slovenian", dict(TextEmbedder("fasttext", "sl").report())["Language"]
        )


if __name__ == "__main__":
    unittest.main()
