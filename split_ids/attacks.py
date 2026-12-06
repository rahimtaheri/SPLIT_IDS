
import numpy as np


def per_sample_bce(y, probability):
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(probability, dtype=np.float64)
    if y.shape != p.shape or not np.isin(y, [0, 1]).all():
        raise ValueError('Aligned binary labels/probabilities required.')
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError('Invalid probabilities.')
    # Match torch.nn.BCELoss: clamp log probabilities at -100, including p=0/1.
    with np.errstate(divide='ignore'):
        log_p = np.maximum(np.log(p), -100.)
        log_one_minus_p = np.maximum(np.log1p(-p), -100.)
    return -(y * log_p + (1 - y) * log_one_minus_p)


def select_labels(clean_y, probability, gamma, mode, rng):
    """Always flip a fresh copy of ORIGINAL labels, never an already flipped array."""
    clean_y = np.asarray(clean_y, dtype=np.int64)
    if not 0 <= gamma <= 1:
        raise ValueError('gamma must be in [0,1].')
    count = int(np.floor(gamma * len(clean_y)))
    losses = per_sample_bce(clean_y, probability)
    if mode == 'rlf':
        indices = rng.choice(len(clean_y), count, replace=False)
    else:
        indices = np.argsort(-losses, kind='stable')[:count]
    labels = clean_y.copy()
    labels[indices] = 1 - labels[indices]
    return labels, np.asarray(indices, dtype=np.int64), losses


def adaptive_ratio(previous_gamma, mean_loss, previous_mean_loss, eta=.05, low=.1, high=.3):
    if previous_mean_loss is None:
        return float(previous_gamma)
    return float(np.clip(previous_gamma + eta * np.sign(mean_loss - previous_mean_loss), low, high))


def perturb_features(clean_x, selected, epsilon, rng, clip_to_unit):
    """Uniform L-infinity-bounded noise is an explicit reconstruction choice."""
    result = np.asarray(clean_x, dtype=np.float32).copy()
    if epsilon < 0:
        raise ValueError('epsilon must be non-negative.')
    if len(selected):
        result[selected] += rng.uniform(-epsilon, epsilon, result[selected].shape).astype(np.float32)
        if clip_to_unit:
            if np.any((clean_x[selected] < -1e-6) | (clean_x[selected] > 1+1e-6)):
                raise ValueError('Clipping requires original training features in [0,1].')
            result[selected] = np.clip(result[selected], 0, 1)
    return result
