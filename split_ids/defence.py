
from time import perf_counter
import numpy as np
from sklearn.neighbors import LocalOutlierFactor


def densout(x, k=50, delta=.5):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or not np.isfinite(x).all() or len(x) <= k:
        raise ValueError(f'DensOut needs finite 2-D features and n > k={k}; received n={len(x)}.')
    start = perf_counter()
    estimator = LocalOutlierFactor(n_neighbors=k, metric='euclidean', algorithm='auto', n_jobs=1)
    estimator.fit(x)
    # Do not use fit_predict: its contamination threshold is not Algorithm 2.
    scores = -estimator.negative_outlier_factor_
    keep = scores <= 1 + delta
    if not keep.any():
        raise ValueError('DensOut removed every sample; no fallback changes the threshold.')
    return keep, scores, perf_counter() - start


def window_filter(x, k=50, delta=.5, window_size=1000):
    """Recompute independent local LOF windows; never change k for a short tail."""
    x = np.asarray(x)
    records = []
    for start in range(0, len(x), window_size):
        window = x[start:start + window_size]
        if len(window) <= k:
            records.append(dict(start=start, samples=len(window), status='insufficient_samples'))
            continue
        keep, _, seconds = densout(window, k, delta)
        records.append(dict(start=start, samples=len(window), retained=int(keep.sum()),
                            seconds=seconds, samples_per_second=len(window)/seconds, status='ok'))
    return records
