from sklearn.linear_model import LogisticRegression


class TabPFNClassifier:
    def __init__(self, **kw):
        self.kw = kw
        self._m = LogisticRegression(max_iter=1000)

    @classmethod
    def create_default_for_version(cls, version, **overrides):
        return cls(version=version, **overrides)

    def fit(self, X, y):
        self._m.fit(X, y)
        return self

    def predict_proba(self, X):
        return self._m.predict_proba(X)
