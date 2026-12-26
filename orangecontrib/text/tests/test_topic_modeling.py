import unittest
from unittest.mock import patch

import numpy as np

from orangecontrib.text import vectorization
from orangecontrib.text.topics import LdaWrapper, LsiWrapper, NmfWrapper
from orangecontrib.text.topics.coherence import coherence_cv
from orangecontrib.text.topics.topics import bow_matrix
from orangecontrib.text.vectorization import BowVectorizer
from orangecontrib.text.corpus import Corpus
from orangecontrib.text import preprocess
from orangecontrib.text.tag import AveragedPerceptronTagger


class BaseTests:
    def test_fit_transform(self):
        topics = self.model.fit_transform(self.corpus)
        self.assertEqual(len(topics), len(self.corpus))
        # np.testing.assert_allclose(topics.X.sum(axis=1), np.ones(len(self.corpus)), rtol=.01)
        return topics

    def test_get_topic_table_by_id(self):
        self.model.fit(self.corpus)
        topic1 = self.model.get_topics_table_by_id(1)
        self.assertEqual(len(topic1), self.corpus.count_unique_tokens())
        self.assertEqual(topic1.metas.shape, (self.corpus.count_unique_tokens(), 2))
        # self.assertAlmostEqual(topic1.W.sum(), 1.)
        self.assertFalse(any(topic1.W == np.nan))

    def test_get_all_topics(self):
        self.model.fit_transform(self.corpus)
        topics = self.model.get_all_topics_table()
        self.assertEqual(len(topics), self.model.actual_topics)
        self.assertTrue(np.all([isinstance(i, float) for i in
                                topics.metas[:, 1]]))

    def test_top_words_by_topic(self):
        self.model.fit(self.corpus)
        words, _ = self.model.get_top_words_by_id(1, num_of_words=10)
        self.assertTrue(all([isinstance(word, str) for word in words]))
        self.assertEqual(len(words), 10)

    def test_vectorized(self):
        corpus = vectorization.BowVectorizer().transform(self.corpus, copy=True)
        topics = self.model.fit_transform(corpus)
        self.assertIsInstance(topics, Corpus)

    def test_report_callback(self):
        prev_progress = -1

        def callback(progress):
            nonlocal prev_progress
            self.assertGreater(progress, prev_progress)
            prev_progress = progress

        self.model.fit(self.corpus, on_progress=callback)
        self.assertLessEqual(prev_progress, 100)

    def test_empty_corpus(self):
        p = preprocess.RegexpTokenizer(pattern='unmatchable')
        empty = p(self.corpus)
        self.assertIsNone(self.model.fit(empty))

    def test_slice(self):
        self.model.fit(self.corpus[:len(self.corpus) // 2])

    def test_get_top_words(self):
        self.model.fit(self.corpus)
        self.assertRaises(ValueError, self.model.get_topics_table_by_id, 1000)

    def test_marginal_probability(self):
        tokens = [['a', 'b', 'c', 'd'],
                  ['a', 'd', 'e'],
                  ['e', 'c']]
        doc_topics = np.array([[0.6, 0.1, 0.3],
                               [0.2, 0.6, 0.2],
                               [0.2, 0.3, 0.5]])
        marg_prob, num_tokens = self.model._marginal_probability(tokens, doc_topics)
        np.testing.assert_allclose(marg_prob, [[0.37777778], [0.31111111], [0.31111111]])
        self.assertEqual(9, num_tokens)

    def test_existing_attributes(self):
        """ doc_topic should not include existing X of corpus, just topics """
        corpus = Corpus.from_file('election-tweets-2016')[:100]
        self.model.fit_transform(corpus)
        self.assertEqual(self.model.doc_topic.shape[1],
                         self.model.actual_topics)

    def test_pos_tags(self):
        corpus = Corpus.from_file('deerwester')
        pp_list = [preprocess.WordPunctTokenizer(),
                   AveragedPerceptronTagger(),
                   preprocess.PosTagFilter("NN")]
        for pp in pp_list:
            corpus = pp(corpus)
        self.model.fit_transform(corpus)
        self.assertTrue(all("_NN" in word for word in
                            self.model.get_top_words_by_id(0, 10)[0]))


class LDATests(unittest.TestCase, BaseTests):
    def setUp(self):
        self.corpus = Corpus.from_file('deerwester')
        self.model = LdaWrapper(num_topics=5)

    def test_too_large_id(self):
        self.model.fit(self.corpus)
        with self.assertRaises(ValueError):
            self.model.get_topics_table_by_id(6)

    def test_fit_transform(self):
        corpus = super().test_fit_transform()
        self.assertEqual(len(corpus.domain.attributes), 5)
        self.assertEqual(corpus.X.shape, (len(self.corpus), 5))
        self.assertEqual(corpus.X.dtype, np.float64)

    def test_random_seed(self):
        corpus1 = self.model.fit_transform(self.corpus)
        corpus2 = self.model.fit_transform(self.corpus)
        np.testing.assert_array_equal(corpus1.X, corpus2.X)


class LsiTest(unittest.TestCase, BaseTests):
    def setUp(self):
        self.corpus = Corpus.from_file('deerwester')
        self.model = LsiWrapper(num_topics=5)

    def test_singular_vectors(self):
        X = BowVectorizer().transform(self.corpus).X.toarray()
        _, s, _ = np.linalg.svd(X)
        self.model.fit_transform(self.corpus)
        np.testing.assert_allclose(
            np.linalg.norm(self.model.doc_topic, axis=0), s[:5])

    def test_rank_lower_than_num_topics(self):
        model = LsiWrapper(num_topics=10)
        topics = model.fit_transform(self.corpus)
        self.assertEqual(9, model.actual_topics)
        self.assertEqual((9, 9), topics.X.shape)
        self.assertEqual(([], []), model.get_top_words_by_id(9))


class NmfTest(unittest.TestCase, BaseTests):
    def setUp(self):
        self.corpus = Corpus.from_file('deerwester')
        self.model = NmfWrapper(num_topics=5)


class TestTermMatrix(unittest.TestCase):
    def setUp(self):
        self.corpus = Corpus.from_file('deerwester')

    def test_transform_new_documents(self):
        for wrapper in (LdaWrapper, LsiWrapper, NmfWrapper):
            with self.subTest(wrapper.name):
                model = wrapper(num_topics=3)
                expected = model.fit_transform(self.corpus).X
                np.testing.assert_allclose(
                    model.transform(self.corpus[2:5]).X, expected[2:5], atol=1e-3)

    def test_uses_bow_features(self):
        bow = BowVectorizer(wglobal=BowVectorizer.IDF).transform(self.corpus)
        X, names = bow_matrix(bow)
        self.assertEqual([a.name for a in bow.domain.attributes], names)
        np.testing.assert_array_equal(X.toarray(), bow.X.toarray())

    def test_normalized(self):
        for wrapper in (LdaWrapper, NmfWrapper):
            with self.subTest(wrapper.name):
                model = wrapper(num_topics=3)
                model.fit_transform(self.corpus)
                np.testing.assert_allclose(model.components.sum(axis=1), 1)
                np.testing.assert_allclose(model.doc_topic.sum(axis=1), 1)


class TestCoherence(unittest.TestCase):
    def test_same_as_gensim(self):
        texts = [d.split() for d in ("a b c d", "a b c", "c d e", "e f", "a f g h")]
        topics = [["a", "b", "c"], ["e", "f", "d"]]
        # computed with gensim 4.4.0, CoherenceModel(..., coherence="c_v")
        self.assertAlmostEqual(0.6439530, coherence_cv(topics, texts), 6)
        self.assertAlmostEqual(
            0.4620385, coherence_cv(topics, texts, window_size=2), 6)

    def test_long_document(self):
        text = list("abcdefgh" * 400) + list("xyz" * 500)
        topics = [["a", "b", "x"], ["y", "z", "h"]]
        with patch("orangecontrib.text.topics.coherence.CHUNK_SIZE", 10 ** 6):
            expected = coherence_cv(topics, [text])
        self.assertAlmostEqual(expected, coherence_cv(topics, [text]))
        with patch("orangecontrib.text.topics.coherence.FLUSH_SIZE", 1):
            self.assertAlmostEqual(expected, coherence_cv(topics, [text]))

    def test_unknown_words(self):
        self.assertTrue(np.isnan(coherence_cv([["x"]], [["a"]])))
        self.assertTrue(np.isnan(coherence_cv([], [["a"]])))

    def test_ngrams_and_pos_tags(self):
        corpus = AveragedPerceptronTagger()(Corpus.from_file('deerwester'))
        corpus.ngram_range = (1, 2)
        model = LsiWrapper(num_topics=2)
        model.fit_transform(corpus)
        self.assertFalse(np.isnan(model.coherence(corpus)))


if __name__ == "__main__":
    unittest.main()
