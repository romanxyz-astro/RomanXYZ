"""Hot-pixel / spike masking (imaging/artifacts.py): undersampled stars survive, spikes do not."""

import numpy as np

from romanxyz.imaging import artifacts

N = 400


def _scene(rng, shift=(0, 0)):
    yy, xx = np.mgrid[:N, :N]
    img = rng.normal(0.0, 1.0, (N, N))
    stars = [(50 + 37 * k + shift[0] + 0.3, 60 + 29 * k + shift[1] + 0.6, 6.0 + 4 * k) for k in range(9)]
    for x0, y0, amp in stars:                      # undersampled PSF (sigma 0.6 px), peaks 6-38 sigma
        img += amp * np.exp(-0.5 * (((xx - x0) / 0.6) ** 2 + ((yy - y0) / 0.6) ** 2))
    return img, stars


def test_spikes_masked_stars_kept():
    rng = np.random.default_rng(1)
    img, stars = _scene(rng)
    hot = []
    while len(hot) < 40:                            # random hot pixels, at least 6 px from any star
        x, y = rng.integers(10, N - 10, 2)
        if min(np.hypot(x - sx, y - sy) for sx, sy, _ in stars) > 6:
            hot.append((x, y))
    for x, y in hot:
        img[y, x] += rng.uniform(8, 200)
    mask = artifacts.spike_mask(img, sigma=5.0, max_area=4, sharpness=5.0, grow=0)
    caught = np.mean([mask[y, x] for x, y in hot])
    assert caught > 0.9
    for x0, y0, _ in stars:
        assert not mask[int(round(y0)) - 2:int(round(y0)) + 3, int(round(x0)) - 2:int(round(x0)) + 3].any()


def test_recurring_hot_pixels_need_several_exposures():
    rng = np.random.default_rng(2)
    fixed = [(rng.integers(10, N - 10), rng.integers(10, N - 10)) for _ in range(20)]
    frames = []
    for k in range(3):                              # three dithers: stars move, hot pixels do not
        img, _ = _scene(rng, shift=(7 * k, 5 * k))
        for x, y in fixed:
            img[y, x] += 30.0
        frames.append(img)
    hot = artifacts.recurring_hot_pixels(frames, sigma=5.0, max_area=4)
    assert all(hot[y, x] for x, y in fixed) and hot.sum() < 3 * len(fixed)
    assert not artifacts.recurring_hot_pixels(frames[:1]).any()
