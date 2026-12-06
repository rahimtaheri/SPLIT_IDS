
import numpy as np


def from_counts(tp, tn, fp, fn):
    if min(tp, tn, fp, fn) < 0 or tp + tn + fp + fn == 0:
        raise ValueError('Confusion counts must be non-negative and non-empty.')
    total = tp + tn + fp + fn
    recall = tp / (tp + fn) if tp + fn else None
    specificity = tn / (tn + fp) if tn + fp else None
    return dict(n=int(total), tp=int(tp), tn=int(tn), fp=int(fp), fn=int(fn),
                accuracy=(tp + tn) / total,
                fpr=fp / (fp + tn) if fp + tn else None,
                precision=tp / (tp + fp) if tp + fp else 0.0,
                recall=recall, specificity=specificity,
                f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
                balanced_accuracy=(recall + specificity) / 2
                if recall is not None and specificity is not None else None)


def binary_metrics(y, probability, threshold=0.5):
    y = np.asarray(y).reshape(-1)
    p = np.asarray(probability).reshape(-1)
    if len(y) != len(p) or not len(y) or not np.isin(y, [0, 1]).all():
        raise ValueError('Non-empty, aligned binary labels and probabilities are required.')
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError('Expected probabilities in [0,1], not logits.')
    pred = (p >= threshold).astype(np.int64)
    return from_counts(np.sum((y == 1) & (pred == 1)),
                       np.sum((y == 0) & (pred == 0)),
                       np.sum((y == 0) & (pred == 1)),
                       np.sum((y == 1) & (pred == 0)))


def pool_metrics(metrics):
    return from_counts(*(sum(m[key] for m in metrics) for key in ('tp', 'tn', 'fp', 'fn')))
