from sklearn.linear_model import LinearRegression


def train_regression_model(X, Y):
    reg = LinearRegression().fit(X, Y)
    return reg
