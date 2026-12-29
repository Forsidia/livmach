"""X-ray preview display processing (livmach.viewer.radiograph)."""
import numpy as np

from livmach.viewer import radiograph


def test_radiograph_bone_bright_air_black():
    h = 1.0
    z, u = np.mgrid[0:200, 0:200]
    r = np.hypot(u - 100, z - 100)
    thick = 2 * np.sqrt(np.clip(80 ** 2 - r ** 2, 0, None))        # a soft-tissue cylinder seen side on
    p = 0.020 * thick
    p[(np.abs(u - 100) < 4) & (r < 70)] += 0.045 * 30               # a bone rod through it
    img = radiograph(p, h)[::-1].astype(float)                     # back to p's row order
    assert img[100, 100] > img[100, 60] + 40                       # bone well above soft tissue
    assert img[5, 5] == 0                                           # air is black
    soft = img[100, 40:90]                                         # the thickness trend is flattened
    assert soft.max() - soft.min() < 120
