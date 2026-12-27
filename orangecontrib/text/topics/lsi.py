import numpy as np
from sklearn.utils.extmath import randomized_svd

from .topics import TopicModel


class LsiWrapper(TopicModel):
    name = 'Latent Semantic Indexing'
    method_name = 'LsiModel'
    has_negative_weights = True

    def _fit(self, X, on_progress):
        k = min(self.num_topics, *X.shape)
        _, s, components = randomized_svd(X, k, n_iter=7, random_state=0)
        # the rank of the matrix can be lower than the number of topics
        rank = np.sum(s > s[0] * max(X.shape) * np.finfo(float).eps)
        self.components = components[:rank]

    def _transform(self, X):
        return X @ self.components.T
