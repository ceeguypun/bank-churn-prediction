from sklearn.base import BaseEstimator, TransformerMixin
import numpy as np

class FeatureEngineerTree(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X['BalancePerSalary'] = X['Balance'] / (X['EstimatedSalary'] + 1e-5)
        X['TenurePerAge'] = X['Tenure'] / (X['Age'] + 1e-5)
        return X


class FeatureEngineerLinear(FeatureEngineerTree):
    def transform(self, X):
        X = super().transform(X)
        X['Age_log'] = np.log1p(X['Age'])
        return X
