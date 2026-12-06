"""Local partitions, training-only scaling/SMOTE, and saved split provenance."""
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from imblearn.over_sampling import SMOTE
from .config import dump_json


@dataclass
class ClientData:
    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    train_ids: np.ndarray
    val_ids: np.ndarray
    test_ids: np.ndarray


def counts(y):
    return {'benign': int(np.sum(y == 0)), 'malicious': int(np.sum(y == 1))}


def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load_table(cfg):
    spec = cfg['data']
    frame = pd.read_csv(spec['csv'])
    frame.columns = frame.columns.str.strip()
    if frame.columns.duplicated().any():
        raise ValueError('Duplicate column names after stripping whitespace.')
    frame.insert(0, '__source_row_id__', np.arange(len(frame)))
    label = spec['label_column']
    if label not in frame:
        raise ValueError(f'Label column {label!r} is absent. Columns: {list(frame.columns)}')
    raw_label = frame[label].astype(str).str.strip()
    benign = [str(v).strip() for v in spec['benign_values']]
    malicious = [str(v).strip() for v in spec['malicious_values']]
    if not benign or not malicious or set(benign) & set(malicious):
        raise ValueError('Supply disjoint explicit benign_values and malicious_values.')
    unknown = sorted(set(raw_label) - set(benign) - set(malicious))
    if unknown:
        raise ValueError(f'Unmapped labels: {unknown}; select the sub-dataset explicitly.')
    y = raw_label.isin(malicious).to_numpy(dtype=np.int64)
    excluded = [label, '__source_row_id__'] + spec['drop_columns']
    if spec['category_column']:
        excluded.append(spec['category_column'])
    features = spec['feature_columns'] or [c for c in frame.columns if c not in excluded]
    if not features or set(features) & set(excluded):
        raise ValueError('Select numeric input features only; labels/identifiers are excluded.')
    missing = set(features) - set(frame.columns)
    if missing:
        raise ValueError(f'Missing features: {missing}')
    # Invalid numeric cells become missing and affected rows are reported and dropped.
    numeric = frame[features].apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan)
    good = numeric.notna().all(axis=1).to_numpy()
    original_rows = len(frame)
    x = numeric.loc[good].to_numpy(dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError('Numeric features overflow float32. Review source units before training.')
    y = y[good]
    ids = frame.loc[good, '__source_row_id__'].to_numpy(dtype=np.int64)
    categories = frame.loc[good, spec['category_column']].astype(str).to_numpy() if spec['category_column'] else raw_label[good].to_numpy()
    if spec['max_rows']:
        x, y, ids, categories = (a[:spec['max_rows']] for a in (x, y, ids, categories))
    expected = spec['expected_counts']
    observed = counts(y)
    if expected and observed != expected:
        raise ValueError(f'Cleaned dataset counts differ: observed {observed}, expected {expected}.')
    if set(np.unique(y)) != {0, 1}:
        raise ValueError('A sub-dataset must contain both classes.')
    return x, y, ids, categories, features, dict(input_rows=original_rows,
        dropped_invalid=int(original_rows - good.sum()), retained_rows=len(x), counts=observed,
        source_sha256=file_hash(spec['csv']))


def client_allocation(y, source_ids, categories, cfg, seed):
    spec = cfg['partition']
    n = spec['clients']
    rng = np.random.default_rng(seed)
    if spec['mode'] == 'random':
        # Random nearly equal sizes. No class-balancing or Dirichlet concentration is imposed.
        for _ in range(spec['allocation_attempts']):
            chunks = np.array_split(rng.permutation(len(y)), n)
            if all(len(np.unique(y[idx])) == 2 for idx in chunks):
                return chunks
        raise ValueError('Could not allocate both classes to every client. Increase data or review allocation settings.')
    manifest = pd.read_csv(spec['manifest'])
    required = {'source_row_id', 'client_id', 'group'}
    if not required <= set(manifest.columns):
        raise ValueError(f'Manifest must include {sorted(required)}.')
    if manifest.source_row_id.duplicated().any() or set(manifest.source_row_id) != set(source_ids):
        raise ValueError('Manifest must assign every CLEANED source row exactly once, with no extra rows.')
    manifest = manifest.set_index('source_row_id').loc[source_ids]
    if set(manifest.client_id) != set(range(n)):
        raise ValueError('Manifest client IDs must cover 0..clients-1.')
    chunks, groups = [], []
    for cid in range(n):
        idx = np.flatnonzero(manifest.client_id.to_numpy() == cid)
        group = manifest.iloc[idx].group.unique()
        if len(group) != 1:
            raise ValueError('Each client must have exactly one group.')
        group = group[0]
        if group == 'benign':
            if np.mean(y[idx] == 0) < spec['predominantly_benign_min']:
                raise ValueError('Benign-specialised client violates its configured class ratio.')
        elif group == 'attack':
            if not np.all(y[idx] == 1) or len(np.unique(categories[idx])) != 1:
                raise ValueError('Attack-specialised client must contain one malicious category only.')
        elif group == 'mixed':
            if len(np.unique(y[idx])) != 2:
                raise ValueError('Mixed client must contain both classes.')
        else:
            raise ValueError(f'Unknown manifest group {group!r}.')
        chunks.append(idx)
        groups.append(group)
    fractions = [groups.count(g) / n for g in ('benign', 'attack', 'mixed')]
    if not np.allclose(fractions, [.4, .4, .2]):
        raise ValueError('Extreme partition requires 40% benign, 40% attack and 20% mixed clients.')
    return chunks


def prepare_data(cfg, seed, output_dir):
    start = perf_counter()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    x, y, ids, categories, features, info = load_table(cfg)
    chunks = client_allocation(y, ids, categories, cfg, seed)
    fractions = cfg['partition']['fractions']
    raw = []
    assignments = []
    for cid, idx in enumerate(chunks):
        strat = y[idx] if cfg['partition']['stratify_local_split'] and len(np.unique(y[idx])) == 2 else None
        train_idx, held_idx = train_test_split(idx, test_size=fractions[1] + fractions[2],
                                              random_state=seed + 1009 * cid, stratify=strat)
        strat = y[held_idx] if cfg['partition']['stratify_local_split'] and len(np.unique(y[held_idx])) == 2 else None
        val_idx, test_idx = train_test_split(held_idx, test_size=fractions[2] / (fractions[1] + fractions[2]),
                                            random_state=seed + 1009 * cid + 1, stratify=strat)
        raw.append((train_idx, val_idx, test_idx))
        for split, rows in zip(('train', 'validation', 'test'), raw[-1]):
            assignments.extend({'source_row_id': int(ids[i]), 'client_id': cid, 'split': split,
                                'label': int(y[i])} for i in rows)
    pd.DataFrame(assignments).to_csv(out / 'split_manifest.csv', index=False)
    # Pooled scaling is optional and explicitly disclosed: it accesses pooled TRAINING extrema.
    shared_scaler = None
    if cfg['preprocessing']['scaler_scope'] == 'pooled_train':
        shared_scaler = MinMaxScaler().fit(x[np.concatenate([r[0] for r in raw])])
    result, audit = [], []
    for cid, (it, iv, ie) in enumerate(raw):
        scaler = shared_scaler or MinMaxScaler().fit(x[it])
        xt, xv, xe = [scaler.transform(x[ix]).astype(np.float32) for ix in (it, iv, ie)]
        yt = y[it].copy()
        before = counts(yt)
        original_ids = ids[it].astype(str)
        smote_status = 'disabled'
        if cfg['preprocessing']['smote']:
            cnt = np.bincount(yt, minlength=2)
            if cnt.min() == 0:
                if cfg['preprocessing']['single_class_smote'] == 'error':
                    raise ValueError(f'Client {cid}: SMOTE cannot operate on a single class.')
                smote_status = 'skipped_single_class_explicit_policy'
            elif cnt.min() == cnt.max():
                smote_status = 'already_balanced'
            else:
                neighbours = cfg['preprocessing']['smote_k_neighbors']
                if cnt.min() <= neighbours:
                    raise ValueError(f'Client {cid}: minority count {cnt.min()} <= SMOTE k={neighbours}. No silent k reduction.')
                sampler = SMOTE(sampling_strategy=cfg['preprocessing']['smote_ratio'],
                                random_state=seed + cid * 101, k_neighbors=neighbours)
                xt, yt = sampler.fit_resample(xt, yt)
                smote_status = 'applied'
        extra_ids = np.array([f'smote_{cid}_{j}' for j in range(len(xt) - len(it))], dtype=str)
        train_ids = np.concatenate([original_ids, extra_ids])
        data = ClientData(xt.astype(np.float32), yt.astype(np.int64), xv, y[iv], xe, y[ie],
                          train_ids, ids[iv].astype(str), ids[ie].astype(str))
        np.savez_compressed(out / f'client_{cid:02d}.npz', **data.__dict__)
        dump_json(out / f'scaler_{cid:02d}.json', dict(feature_names=features,
            data_min=scaler.data_min_.tolist(), data_max=scaler.data_max_.tolist(),
            scale=scaler.scale_.tolist(), offset=scaler.min_.tolist()))
        audit.append(dict(client=cid, train_before_smote=before, train_after_smote=counts(data.y_train),
                          validation=counts(data.y_val), test=counts(data.y_test), smote_status=smote_status))
        result.append(data)
    info.update(seed=seed, features=features, clients=audit, preprocessing_seconds=perf_counter() - start)
    dump_json(out / 'data_audit.json', info)
    return result, info
