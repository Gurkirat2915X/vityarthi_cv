import numpy as np

from app.services.image_pipeline import order_points


def test_order_points_returns_consistent_order():
    pts = np.array([[250, 400], [40, 30], [300, 20], [10, 380]], dtype="float32")
    ordered = order_points(pts)

    tl, tr, br, bl = ordered
    assert tl[0] <= tr[0]
    assert bl[0] <= br[0]
    assert tl[1] <= bl[1]
    assert tr[1] <= br[1]
