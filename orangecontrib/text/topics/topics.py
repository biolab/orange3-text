import numpy as np
import scipy.sparse as sp

from Orange.data import StringVariable, ContinuousVariable, Domain
from Orange.data.table import Table
from Orange.util import dummy_callback

from orangecontrib.text.topics.coherence import coherence_cv
from orangecontrib.text.vectorization import BowVectorizer

MAX_WORDS = 1000


class Topic(Table):
    """ Dummy wrapper for Table so signals can distinguish Topic from Data.
    """

    def __new__(cls, *args, **kwargs):
        """ Bypass Table.__new__. """
        return object.__new__(Topic)


class Topics(Table):
    """ Dummy wrapper for Table so signals can distinguish All Topics from Data.
    """
    @classmethod
    def from_file(cls, filename):
        t = super().from_file(filename)
        if not isinstance(t, cls):
            t = cls.from_numpy(t.domain, t.X, t.Y, t.metas, t.W, attributes=t.attributes)
        return t


def bow_matrix(corpus):
    """
    Bag of words for topic models. Uses bag-of-words features if the corpus
    already has them, otherwise computes counts. Words that do not appear in
    the corpus are skipped.

    Returns
    -------
    Sparse document-term matrix and a list of words
    """
    def bow_features(corpus):
        return [i for i, attribute in enumerate(corpus.domain.attributes)
                if 'bow-feature' in attribute.attributes]

    columns = bow_features(corpus)
    if not columns:
        corpus = BowVectorizer().transform(corpus)
        columns = bow_features(corpus)

    X = sp.csc_matrix(corpus.X)[:, columns]
    keep = np.flatnonzero(np.asarray(X.sum(axis=0)).ravel() > 0)
    names = [corpus.domain.attributes[columns[i]].name for i in keep]
    return X[:, keep].tocsr().astype(float), names


def normalize_rows(x):
    """ Scale rows to sum to 1; keep rows with only zeros """
    sums = x.sum(axis=1, keepdims=True)
    return np.divide(x, sums, out=np.zeros_like(x, dtype=float), where=sums > 0)


class TopicModel:
    """
    Base class for topic models. Subclasses implement `_fit`, which sets
    `components` (a topic-word matrix), and `_transform`, which returns a
    document-topic matrix.
    """
    name = NotImplemented
    # stored in the output and used by other widgets (e.g. Word Cloud), also
    # with data saved in previous versions; do not change
    method_name = NotImplemented
    has_negative_weights = False    # whether words can negatively contribute
    # to a topic

    def __init__(self, num_topics=10):
        self.num_topics = num_topics
        self._reset()

    def _reset(self):
        self.model = None
        self.components = None
        self.feature_names = []
        self.topic_names = []
        self.doc_topic = None
        self.tokens = None

    def _fit(self, X, on_progress):
        raise NotImplementedError

    def _transform(self, X):
        raise NotImplementedError

    @property
    def n_words(self):
        return len(self.feature_names)

    @property
    def actual_topics(self):
        """ Number of topics found; can be lower than requested """
        return 0 if self.components is None else len(self.components)

    def fit(self, corpus, on_progress=dummy_callback):
        """ Train the model with the corpus.

        Args:
            corpus (Corpus): A corpus to learn topics from.
        """
        self._reset()
        X, feature_names = bow_matrix(corpus)
        if X.shape[1] == 0:
            return
        self.feature_names = feature_names
        self._fit(X, on_progress)
        self.topic_names = [f'Topic {i + 1}' for i in range(self.actual_topics)]

    def _term_matrix(self, corpus):
        """ Document-term matrix with the same columns as in training """
        X, names = bow_matrix(corpus)
        if names == self.feature_names:
            return X
        index = {name: i for i, name in enumerate(self.feature_names)}
        known = [(i, index[name]) for i, name in enumerate(names) if name in index]
        source, target = np.array(known, dtype=int).reshape(-1, 2).T
        X = X[:, source].tocoo()
        return sp.csr_matrix(
            (X.data, (X.row, target[X.col])), shape=(X.shape[0], self.n_words)
        )

    def transform(self, corpus):
        """ Create a table with topics representation. """
        if self.components is None:
            raise ValueError("Corpus contains no tokens")
        matrix = np.asarray(self._transform(self._term_matrix(corpus)), dtype=float)
        corpus = corpus.extend_attributes(matrix, self.topic_names)
        self.doc_topic = matrix
        self.tokens = corpus.tokens
        corpus.store_tokens(self.tokens)
        return corpus

    def fit_transform(self, corpus, **kwargs):
        self.fit(corpus, **kwargs)
        return self.transform(corpus)

    def coherence(self, corpus, num_of_words=20):
        """ C_v coherence of topics """
        texts = corpus.ngrams_iterator(' ', include_postags=True)
        return coherence_cv(self._topics_words(num_of_words), texts)

    def get_topics_table_by_id(self, topic_id):
        """ Transform topics to table. """
        words = self._topics_words(MAX_WORDS)
        weights = self._topics_weights(MAX_WORDS)
        if topic_id >= len(words):
            raise ValueError("Too large topic ID.")

        num_words = len(words[topic_id])

        data = np.zeros((num_words, 2), dtype=object)
        data[:, 0] = words[topic_id]
        data[:, 1] = weights[topic_id]

        metas = [StringVariable(self.topic_names[topic_id]),
                 ContinuousVariable(f"Topic {topic_id + 1} weights")]
        metas[-1]._out_format = '%.2e'

        domain = Domain([], metas=metas)
        t = Topic.from_numpy(
            domain, X=np.zeros((num_words, 0)), metas=data, W=data[:, 1]
        )
        t.name = f"Topic {topic_id + 1}"

        t.attributes["topic-method-name"] = self.method_name
        return t

    @staticmethod
    def _marginal_probability(tokens, doc_topic):
        """
        Compute marginal probability of a topic, that is the probability of a
        topic across all documents.

        :return: np.array of marginal topic probabilities
        :return: number of tokens
        """
        doc_length = [len(i) for i in tokens]
        num_tokens = sum(doc_length)
        doc_length[:] = [x / num_tokens for x in doc_length]
        return np.reshape(np.sum(doc_topic.T * doc_length, axis=1), (-1, 1)),\
            num_tokens

    def get_all_topics_table(self):
        """ Transform all topics to table. """
        all_words = self._topics_words(self.n_words)
        all_weights = self._topics_weights(self.n_words)
        sorted_words = sorted(all_words[0])
        n_topics = len(all_words)

        X = []
        for words, weights in zip(all_words, all_weights):
            weights = [we for wo, we in sorted(zip(words, weights))]
            X.append(weights)
        X = np.array(X)

        # take only first n_topics; e.g. when user requested 10, but LSI
        # returns only 9 — when the rank is lower than num_topics requested
        names = np.array(self.topic_names[:n_topics], dtype=object)[:, None]

        attrs = [ContinuousVariable(w) for w in sorted_words]
        metas = [StringVariable('Topics'),
                 ContinuousVariable('Marginal Topic Probability')]

        marg_proba, num_tokens = self._marginal_probability(self.tokens,
                                                            self.doc_topic)
        topic_proba = np.array(marg_proba, dtype=object)

        t = Topics.from_numpy(Domain(attrs, metas=metas), X=X,
                              metas=np.hstack((names, topic_proba)))
        t.name = 'All topics'
        # required for distinguishing between models in OWRelevantTerms
        t.attributes.update([('Model', f'{self.name}'),
                             ('Number of tokens', num_tokens)])
        return t

    def get_top_words_by_id(self, topic_id, num_of_words=10):
        topics = self._topics_words(num_of_words=num_of_words)
        weights = self._topics_weights(num_of_words=num_of_words)
        if not 0 <= topic_id < self.num_topics:
            raise ValueError("Invalid {}".format(topic_id))
        elif topic_id >= len(topics):
            return [], []
        return topics[topic_id], weights[topic_id]

    def _top_indices(self, num_of_words):
        weights = np.abs(self.components)
        return np.argsort(-weights, axis=1, kind="stable")[:, :num_of_words]

    def _topics_words(self, num_of_words):
        """ Returns list of list of topic words. """
        return [[self.feature_names[i] for i in indices]
                for indices in self._top_indices(num_of_words)]

    def _topics_weights(self, num_of_words):
        """ Returns list of list of topic weights. """
        return [list(topic[indices]) for topic, indices in
                zip(self.components, self._top_indices(num_of_words))]
