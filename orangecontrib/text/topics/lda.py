import numpy as np
from sklearn.decomposition import LatentDirichletAllocation

from .topics import TopicModel, normalize_rows


class LdaWrapper(TopicModel):
    name = 'Latent Dirichlet Allocation'
    method_name = 'LdaModel'
    # the number of passes over the corpus
    n_passes = 20

    def _fit(self, X, on_progress):
        self.model = LatentDirichletAllocation(
            n_components=self.num_topics,
            total_samples=X.shape[0],
            max_doc_update_iter=200,
            random_state=0,
        )
        # equal to fit with learning_method="online", but can report progress
        for i in range(self.n_passes):
            self.model.partial_fit(X)
            on_progress((i + 1) / self.n_passes)
        self.components = normalize_rows(self.model.components_)

    def _transform(self, X):
        return self.model.transform(X)

    def log_perplexity(self, corpus):
        """ Natural logarithm of the perplexity of the corpus """
        return np.log(self.model.perplexity(self._term_matrix(corpus)))
