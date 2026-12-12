import numpy as np

def apply_homogeneous_transform(T: list, points: list) -> np.ndarray:
    """
    Returns transformed points with shape (3,) or (N, 3).
    """
    # Write code here
    t_ = np.array(T)
    points_ = np.array(points)
    dim = points_.ndim == 1
    if(dim):
        points_ = points_.reshape(1,3)
    ones = np.ones((points_.shape[0], 1))
    points_h = np.hstack((points_,ones))
    transformed = (t_ @ points_h.T).T
    result = transformed[:, :3]
    return result[0] if dim else result