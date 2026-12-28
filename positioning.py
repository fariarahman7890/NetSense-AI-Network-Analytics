"""Synthetic indoor localization from a separately calibrated radio map."""
import json
import numpy as np

ANCHORS = np.array([[0., 0.], [20., 0.], [0., 12.], [20., 12.], [10., 6.]])


def fingerprint(xy):
    distances = np.linalg.norm(xy[:, None] - ANCHORS, axis=2)
    return -40 - 21 * np.log10(np.maximum(1., distances))


def locate(signal, radio_map, coordinates, k=5):
    """Compare only visible anchors. Reject frames with fewer than two."""
    visible = np.isfinite(signal)
    if visible.sum() < 2:
        return None
    distances = np.linalg.norm(radio_map[:, visible] - signal[visible], axis=1)
    nearest = np.argsort(distances, kind="stable")[:k]
    return np.average(coordinates[nearest], axis=0, weights=1 / (distances[nearest] + 1e-6))


def experiment(seed):
    rng = np.random.default_rng(seed)
    grid = np.array([(x,y) for x in range(21) for y in range(13)], dtype=float)
    calibration = fingerprint(grid) + rng.normal(0, .8, (len(grid), len(ANCHORS)))
    t = np.linspace(0, 4*np.pi, 360, endpoint=False)
    true = np.column_stack([10 + 8*np.cos(t), 6 + 5*np.sin(2*t)])
    obs = fingerprint(true) + rng.normal(0, 2, (len(t), len(ANCHORS)))
    missing = rng.random(obs.shape)
    rows = []
    for drop in (0., .2, .4, .6):
        signals = np.where(missing < drop, np.nan, obs)
        for k in (1,5):
            errors = []
            for signal, actual in zip(signals, true):
                estimate = locate(signal, calibration, grid, k)
                if estimate is not None:
                    errors.append(np.linalg.norm(estimate-actual))
            rows.append(dict(seed=seed, loss=drop, neighbors=k, frames=len(t),
                             valid=len(errors), median_m=float(np.median(errors)),
                             p95_m=float(np.percentile(errors,95))))
    return rows


if __name__ == "__main__":
    print(json.dumps([r for seed in range(10) for r in experiment(seed)], indent=2))
