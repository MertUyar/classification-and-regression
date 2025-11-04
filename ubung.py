import numpy as np
import sklearn.datasets as ds
import matplotlib.pyplot as plt
import linear_regression

def create_blob_datasets() -> [np.ndarray, np.ndarray]:
    return ds.make_blobs(
        n_samples=500, random_state=0, centers =[[-1.5,-1.5],[1.5,1.5]]
    )

def predict_1(x: np.ndarray) -> int:
    if x[0] < 0 and x[1] < 0:
        return 0
    else:
        return 1
    
def accuracy(y: np.ndarray, y_pred: np.ndarray) -> float:
    num_correct = 0
    num_total = y.shape[0]
    for y_i, y_pred_i in zip(y, y_pred):
        if y_i == y_pred_i:
            num_correct += 1

    return num_correct / num_total*100

def predict_2(x: np.ndarray) -> int:
    if -x[0] > x[1]:
        return 0
    else:
        return 1       

def visualize():
    X, y = create_blob_datasets()
    beta_hat = linear_regression.perform_linear_regression(X=X, y=y)
    y_hat = linear_regression.compute_predictions(X=X, beta=beta_hat)
    mse = linear_regression.compute_mse(y_true=y, y_pred=y_hat)
    print(f'Mean Squared Error: {mse:.4f}')
    plt.figure(figsize=(6, 6))
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap='viridis', s=35, edgecolor='k', alpha=0.9)
    
    plt.plot(X, y_hat, 'b:', linewidth=3, label='Trained Regression Line')

    plt.xlabel('x0')
    plt.ylabel('y0')
    plt.title('make_blobs dataset')
    plt.grid(True)
    plt.show()