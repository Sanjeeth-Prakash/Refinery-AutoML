"""Model wrapper saved inside the .pkl so predictions come back as original labels."""
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.preprocessing import LabelEncoder


class EncodedClassifier(ClassifierMixin, BaseEstimator):
    """For estimators (XGBoost) that only accept integer class labels."""

    def __init__(self, estimator=None):
        self.estimator = estimator

    def fit(self, X, y):
        self.encoder_ = LabelEncoder()
        self.estimator_ = clone(self.estimator).fit(X, self.encoder_.fit_transform(y))
        self.classes_ = self.encoder_.classes_
        return self

    def predict(self, X):
        return self.encoder_.inverse_transform(self.estimator_.predict(X))
