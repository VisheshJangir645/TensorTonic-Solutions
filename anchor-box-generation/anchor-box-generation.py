import numpy as np
def generate_anchors(feature_size: int, image_size: float, scales: list[float], aspect_ratios: list[float]) -> list[list[float]]:
    """
    Returns a list of [x1, y1, x2, y2] anchor boxes.
    """
    # Write code here
    stride = image_size/feature_size
    c=[]
    for i in range(feature_size):
        for j in range(feature_size):
            cx = (j+0.5)*stride
            cy = (i+0.5)*stride
            for s in scales:
                for r in aspect_ratios:
                    w = s*(r**(1/2))
                    h = s/(r**(1/2))
                    c.append([float(cx-(w/2)),float(cy-(h/2)),float(cx+(w/2)),float(cy+(h/2))])
    return c;