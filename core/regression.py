import numpy as np
from sklearn.linear_model import LinearRegression


def train_regression_model(X, XA):
    X, XA = np.array(X).reshape(-1, 1), np.array(XA).reshape(-1, 1)
    reg = LinearRegression().fit(X, XA)
    return reg
