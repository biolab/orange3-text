""" This module constructs a new corpus with tokens as features.

First create a corpus::

    >>> from orangecontrib.text import Corpus
    >>> corpus = Corpus.from_file('deerwester')
    >>> corpus.domain
    [ | Category] {Text}

Then create :class:`BowVectorizer` object and call transform:

    >>> from orangecontrib.text.vectorization.bagofwords import BowVectorizer
    >>> bow = BowVectorizer()
    >>> new_corpus = bow.transform(corpus)
    >>> new_corpus.domain
    [a, abc, and, applications, binary, computer, engineering, eps, error, for,
    generation, graph, human, in, interface, intersection, iv, lab, machine,
    management, measurement, minors, of, opinion, ordering, paths, perceived,
    quasi, random, relation, response, survey, system, testing, the, time, to,
    trees, unordered, user, well, widths | Category] {Text}

"""

from collections import OrderedDict
from functools import partial

import numpy as np
import scipy.sparse as sp
from Orange.util import dummy_callback
from sklearn.preprocessing import normalize

from orangecontrib.text.preprocess.dictionary import Dictionary
from orangecontrib.text.vectorization.base import BaseVectorizer,\
    SharedTransform, VectorizationComputeValue


class BowVectorizer(BaseVectorizer):
    name = 'BoW Vectorizer'

    COUNT = 'Count'
    BINARY = 'Binary'
    SUBLINEAR = 'Sublinear'
    NONE = '(None)'
    IDF = 'IDF'
    SMOOTH = 'Smooth IDF'
    L1 = 'L1 (Sum of elements)'
    L2 = 'L2 (Euclidean)'

    wlocals = OrderedDict((
        (COUNT, lambda tf: tf),
        (BINARY, lambda tf: np.greater(tf, 0).astype(int) if tf.size
                            else np.array([], dtype=int)),
        (SUBLINEAR, lambda tf: 1 + np.log(tf)),
    ))

    wglobals = OrderedDict((
        (NONE, lambda df, N: 1),
        (IDF, lambda df, N: np.log(N/df)),
        (SMOOTH, lambda df, N: np.log(1 + N/df)),
    ))

    norms = OrderedDict((
        (NONE, None),
        (L1, partial(normalize, norm='l1')),
        (L2, partial(normalize, norm='l2')),
    ))

    def __init__(self, norm=NONE, wlocal=COUNT, wglobal=NONE):
        self.norm = norm
        self.wlocal = wlocal
        self.wglobal = wglobal

    @staticmethod
    def _count_matrix(documents, dictionary):
        """ Sparse document-term matrix with word counts """
        indptr, indices, data = [0], [], []
        for doc in documents:
            for index, count in dictionary.doc2bow(doc):
                indices.append(index)
                data.append(count)
            indptr.append(len(indices))
        return sp.csr_matrix(
            (np.array(data, dtype=float), indices, indptr),
            shape=(len(documents), len(dictionary))
        )

    def _transform(self, corpus, source_dict=None, callback=dummy_callback):
        if len(corpus) == 0:
            return corpus
        temp_corpus = list(corpus.ngrams_iterator(' ', include_postags=True))
        if not source_dict:
            corpus.store_tokens(temp_corpus)
            dic = Dictionary(temp_corpus, prune_at=None)
        else:
            dic = source_dict
        if len(dic) == 0:
            return corpus
        callback(0.3)
        X = self._count_matrix(temp_corpus, dic)
        callback(0.6)

        doc_freq = np.array([dic.dfs[i] for i in range(len(dic))])
        weights = np.broadcast_to(
            self.wglobals[self.wglobal](doc_freq, dic.num_docs), len(dic))
        X.data = self.wlocals[self.wlocal](X.data) * weights[X.indices]
        # words that appear in all documents have idf equal to 0
        X.eliminate_zeros()
        norm = self.norms[self.norm]
        if norm:
            X = norm(X)
        callback(0.9)

        # set compute values
        shared_cv = SharedTransform(self, corpus.used_preprocessor, source_dict=dic)
        cv = [VectorizationComputeValue(shared_cv, dic[i]) for i in range(len(dic))]

        corpus = self.add_features(corpus, X, dic, cv, var_attrs={'bow-feature': True})
        callback(1)
        return corpus
