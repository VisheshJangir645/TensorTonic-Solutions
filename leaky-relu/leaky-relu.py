import numpy as np

def leaky_relu(x: list | float, alpha: float = 0.01) -> np.ndarray:
    """
    Returns elementwise Leaky ReLU values as a NumPy array matching the input shape.
    """
    x_ = np.array(x, dtype = float)
    mask = x_ >= 0
    x_new = np.where(mask, x_, x_*alpha)
    return x_new