import numpy as np
import sklearn.datasets as ds
import matplotlib.pyplot as plt

def perform_linear_regression(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.linalg.inv(X.T @ X) @ X.T @ y

def compute_predictions(X: np.ndarray, beta: np.ndarray) -> np.ndarray:
    return X @ beta

def compute_mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean((y_true - y_pred) ** 2))