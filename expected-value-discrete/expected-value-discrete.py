import numpy as np

def expected_value_discrete(x: list, p: list) -> float:
    """
    Returns the expected value as a Python float.
    """
    # Write code here
    x_ = np.array(x, dtype = float)
    p_ = np.array(p, dtype = float)
    e = np.dot(x_,p_)
    return e