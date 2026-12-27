from sklearn.decomposition import NMF

from .topics import TopicModel, normalize_rows


class NmfWrapper(TopicModel):
    name = 'Non-negative Matrix Factorization'
    method_name = 'Nmf'

    def _fit(self, X, on_progress):
        # default initialization (nndsvda) fails in scikit-learn 1.8 with numpy 2.5
        self.model = NMF(
            n_components=self.num_topics, init="random", max_iter=400, random_state=0
        )
        self.model.fit(X)
        self.components = normalize_rows(self.model.components_)

    def _transform(self, X):
        return normalize_rows(self.model.transform(X))
