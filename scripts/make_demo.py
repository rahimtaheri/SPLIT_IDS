
from pathlib import Path
import numpy as np
import pandas as pd


def main():
    out = Path('demo_data')
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(321)
    y = np.repeat([0, 1], [1600, 800])
    x = rng.normal(size=(len(y), 8)) + .7 * y[:, None]
    order = rng.permutation(len(y))
    df = pd.DataFrame(x[order], columns=[f'f{i}' for i in range(x.shape[1])])
    df['Label'] = y[order]
    df.to_csv(out / 'toy.csv', index=False)
    # Stress-test fixture with equal numbers of benign/attack/mixed CLIENTS (40/40/20).
    records, assignment = [], []
    row_id = 0
    for cid in range(5):
        group = 'benign' if cid < 2 else 'attack' if cid < 4 else 'mixed'
        labels = np.zeros(160, dtype=int) if group == 'benign' else np.ones(160, dtype=int) if group == 'attack' else np.tile([0, 1], 80)
        values = rng.normal(size=(160, 8)) + .7 * labels[:, None]
        for v, label in zip(values, labels):
            records.append({**dict(zip([f'f{i}' for i in range(8)], v)), 'Label': label})
            assignment.append(dict(source_row_id=row_id, client_id=cid, group=group))
            row_id += 1
    pd.DataFrame(records).to_csv(out / 'toy_extreme.csv', index=False)
    pd.DataFrame(assignment).to_csv(out / 'extreme_manifest.csv', index=False)
    print('Created synthetic data in demo_data/. ')


if __name__ == '__main__':
    main()
