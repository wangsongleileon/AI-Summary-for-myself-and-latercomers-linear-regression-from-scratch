# linear_regression.py
import numpy as np
import matplotlib.pyplot as plt

class LinearRegression:
    def __init__(self, lr=0.001, epochs=1000, verbose=False):
        self.lr = lr
        self.epochs = epochs
        self.verbose = verbose
        self.w = None
        self.b = None
        self.loss_history = []

    def fit(self, X, y):
        X = np.array(X)
        y = np.array(y)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must have same number of samples.")
        
        n_samples, n_features = X.shape
        self.w = np.zeros(n_features)
        self.b = 0.0

        for epoch in range(self.epochs):
            y_pred = X @ self.w + self.b
            loss = np.mean((y_pred - y) ** 2)
            self.loss_history.append(loss)

            dw = (2 / n_samples) * X.T @ (y_pred - y)
            db = (2 / n_samples) * np.sum(y_pred - y)

            self.w -= self.lr * dw
            self.b -= self.lr * db

            if self.verbose and epoch % max(1, self.epochs // 10) == 0:
                print(f"Epoch {epoch}, Loss: {loss:.6f}")

    def predict(self, X):
        if self.w is None:
            raise RuntimeError("Model not fitted! Call fit() first.")
        X = np.array(X)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if X.shape[1] != len(self.w):
            raise ValueError("Feature dimension mismatch!")
        return X @ self.w + self.b

    def score(self, X, y):
        y_pred = self.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        return 1 - (ss_res / ss_tot) if ss_tot != 0 else 0.0

    def plot_loss_history(self):
        plt.figure(figsize=(8, 5))
        plt.plot(self.loss_history)
        plt.title("Training Loss Curve")
        plt.xlabel("Epoch")
        plt.ylabel("MSE Loss")
        plt.grid(True)
        plt.show()

    def plot_predictions_vs_true(self, X, y):
        y_pred = self.predict(X)
        plt.figure(figsize=(8, 5))
        plt.scatter(range(len(y)), y, color='blue', label='True')
        plt.scatter(range(len(y_pred)), y_pred, color='red', label='Predicted')
        plt.title("True vs Predicted Values")
        plt.xlabel("Sample Index")
        plt.ylabel("Value")
        plt.legend()
        plt.grid(True)
        plt.show()