
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from .config import dump_json

METRICS = ['accuracy', 'fpr', 'precision', 'recall', 'f1', 'balanced_accuracy']


def collect(root):
    rows = []
    for path in sorted(Path(root).rglob('result.json')):
        r = json.loads(path.read_text())
        if 'metrics' not in r:
            continue
        c = json.loads((path.parent / 'config.json').read_text())
        rows.append(dict(dataset=r['dataset'], seed=r['seed'], attack=r['attack'],
            defence=r['defence'], compromised=len(r['compromised_clients']), gamma=r['gamma'],
            k=r['k'], delta=r['delta'], clients=c['partition']['clients'],
            partition=c['partition']['mode'], status=r['implementation_status'],
            source_sha256=r['source_sha256'], split_sha256=r['split_sha256'],
            pairing_signature=r['pairing_signature'], path=str(path.parent),
            preprocessing_seconds=r['preprocessing_seconds'], training_seconds=r['training_seconds'],
            filtering_seconds=r['filtering_seconds'], peak_rss_mb=r['peak_rss_bytes_sampled']/1024**2,
            **r['metrics']))
    if not rows:
        raise ValueError(f'No completed runs found under {root}.')
    return pd.DataFrame(rows)


def summarise(root, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    raw = collect(root)
    raw.to_csv(out / 'per_run.csv', index=False)
    write_client_summaries(raw, out)
    keys = ['dataset', 'attack', 'defence', 'compromised', 'gamma', 'k', 'delta', 'clients', 'partition', 'status', 'source_sha256', 'pairing_signature']
    records = []
    for identity, group in raw.groupby(keys, dropna=False):
        if group.seed.duplicated().any():
            raise ValueError('Duplicate seed/setting. Summarise one suite at a time or remove duplicate run folders.')
        row = dict(zip(keys, identity))
        row['runs'] = len(group)
        for metric in METRICS + ['training_seconds', 'filtering_seconds', 'peak_rss_mb']:
            values = group[metric]
            row[metric + '_mean'] = float(values.mean()) if values.notna().any() else None
            row[metric + '_sd'] = float(values.std(ddof=1)) if values.notna().sum() > 1 else None
            row[metric + '_defined_runs'] = int(values.notna().sum())
        records.append(row)
    summary = pd.DataFrame(records)
    summary.to_csv(out / 'mean_sd.csv', index=False)
    return raw, summary


def escape(s):
    return str(s).replace('_', r'\_').replace('%', r'\%').replace('&', r'\&').replace('#', r'\#')


def write_latex(summary, out):
    """Compact manuscript-style cyan table. Undefined metrics remain '--'."""
    lines = [r'\begin{table}[t]', r'\centering',
        r'\caption{Computed server performance. Values are percentages and means over the available independent runs; $n$ identifies the run count.}',
        r'\label{tab:reconstructed-results}', r'\scriptsize', r'\setlength{\tabcolsep}{4pt}',
        r'\begin{tabular}{|l|l|c|c|c|c|c|c|}', r'\hline',
        r'\rowcolor{LightCyan} Dataset & Setting & C\# & $n$ & Acc. & FPR & F1 & BA \\ \hline']
    for _, row in summary.iterrows():
        method = row.attack.upper() + ('+DensOut' if row.defence else '')
        method += f' (g={row.gamma:g}, N={int(row.clients)}'
        if row.defence:
            method += f', k={int(row.k)}, d={row.delta:g}'
        method += ')' 
        values = [escape(row.dataset), escape(method), str(int(row.compromised)), str(int(row.runs))]
        for metric in ('accuracy', 'fpr', 'f1', 'balanced_accuracy'):
            v = row[metric + '_mean']
            values.append('--' if pd.isna(v) else f'{100*v:.2f}')
        lines.append(' & '.join(values) + r' \\ \hline')
    lines += [r'\end{tabular}', r'\end{table}']
    Path(out).write_text('\n'.join(lines) + '\n')


def holm(pvalues):
    pvalues = np.asarray(pvalues, dtype=float)
    order = np.argsort(pvalues)
    adjusted = np.empty(len(pvalues))
    running = 0.
    for rank, idx in enumerate(order):
        running = max(running, (len(pvalues) - rank) * pvalues[idx])
        adjusted[idx] = min(1., running)
    return adjusted


def paired_statistics(root, out, compromised, gamma=.2, k=50, delta=.5):
    frame = collect(root)
    frame = frame[(frame.attack == 'clp') & (frame.compromised == compromised)
                  & np.isclose(frame.gamma, gamma) & (frame.partition == 'random')]
    baseline = frame[~frame.defence]
    treatment = frame[frame.defence & (frame.k == k) & np.isclose(frame.delta, delta)]
    keys = ['dataset', 'seed', 'source_sha256', 'split_sha256', 'pairing_signature']
    if baseline.duplicated(keys).any() or treatment.duplicated(keys).any():
        raise ValueError('Duplicate paired observations. Select one suite root.')
    paired = baseline.merge(treatment, on=keys, suffixes=('_clp', '_densout'), validate='one_to_one')
    if len(paired) != len(baseline) or len(paired) != len(treatment) or len(paired) < 2:
        raise ValueError('Missing/unmatched pairs or fewer than two pairs. No p-value is manufactured.')
    tests = []
    for metric in ('accuracy', 'fpr'):
        a, b = paired[metric + '_clp'], paired[metric + '_densout']
        diff = b - a
        if np.all(diff == 0):
            statistic, p = 0., 1.
        else:
            result = wilcoxon(a.to_numpy(), b.to_numpy(), alternative='two-sided',
                              zero_method='wilcox', correction=False, method='auto')
            statistic, p = float(result.statistic), float(result.pvalue)
        tests.append(dict(metric=metric, statistic=statistic, p_raw=p, pairs=len(paired),
                          median_difference=float(diff.median())))
    for record, adjusted in zip(tests, holm([t['p_raw'] for t in tests])):
        record['p_holm'] = float(adjusted)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paired.to_csv(out / 'wilcoxon_pairs.csv', index=False)
    dump_json(out / 'wilcoxon.json', dict(tests=tests,
        family='two tests: accuracy and FPR, at the explicitly selected attack setting',
        note='Dataset-run pairs are pooled as described in the manuscript; cross-dataset independence is an inferential assumption.'))
    return tests


def plot_no_attack(root, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    frame = collect(root)
    frame = frame[(frame.attack == 'none') & ~frame.defence]
    datasets = sorted(frame.dataset.unique())
    if not datasets:
        raise ValueError('No no-attack runs.')
    fig, axes = plt.subplots(1, len(datasets), figsize=(4*len(datasets), 3.8), squeeze=False)
    for ax, dataset in zip(axes[0], datasets):
        group = frame[frame.dataset == dataset]
        if group.seed.duplicated().any():
            raise ValueError('Select one no-attack suite, not duplicate runs.')
        tables = []
        for _, row in group.iterrows():
            t = pd.read_csv(Path(row.path) / 'test_metrics.csv', dtype={'client': str})
            t['seed'] = row.seed
            tables.append(t)
        metrics = pd.concat(tables).groupby('client').accuracy.mean()
        labels = sorted([c for c in metrics.index if c != 'server'], key=int) + ['server']
        values = metrics.loc[labels].to_numpy() * 100
        ax.bar(range(len(labels)), values, color=['#4472C4']*(len(labels)-1)+['#548235'], width=.35)
        lower = min(50, int(np.floor(values.min()/5)*5))
        ax.set_ylim(lower, 100)
        ax.set_yticks(range(lower,101,5))
        locations = list(range(0,len(labels)-1,2))+[len(labels)-1]
        ax.set_xticks(locations, [labels[i] for i in locations], rotation=45, ha='right')
        ax.set_ylabel('Accuracy (%)')
        ax.set_xlabel('Client number')
        ax.set_title(dataset.replace('_',' '), fontsize=10)
        ax.text(len(labels)-1, values[-1]+.5, f'{values[-1]:.2f}', ha='center', fontsize=8)
        ax.grid(axis='y', alpha=.25)
        ax.set_axisbelow(True)
    fig.tight_layout()
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    fig.savefig(out/'no_attack_accuracy.pdf',bbox_inches='tight')
    fig.savefig(out/'no_attack_accuracy.png',dpi=300,bbox_inches='tight')
    plt.close(fig)


def write_client_summaries(raw, out):
    tables = []
    for _, row in raw.iterrows():
        table = pd.read_csv(Path(row.path) / 'test_metrics.csv', dtype={'client': str})
        for key in ('dataset','seed','attack','defence','compromised','gamma','k','delta','clients','partition','status','pairing_signature'):
            table[key] = row[key]
        tables.append(table)
    combined = pd.concat(tables, ignore_index=True)
    combined.to_csv(Path(out)/'client_per_run.csv', index=False)
    keys = ['dataset','client','attack','defence','compromised','gamma','k','delta','clients','partition','status','pairing_signature']
    combined.groupby(keys)[METRICS].agg(['mean','std','count']).to_csv(Path(out)/'client_mean_sd.csv')


def sensitivity_across_datasets(raw, out):
    frame=raw[(raw.attack=='clp') & raw.defence & (raw.clients==20) & (raw.compromised==4)]
    if frame.dataset.nunique()!=4:
        return False
    keys=['gamma','k','delta','seed']
    if frame.duplicated(keys+['dataset']).any():
        raise ValueError('Duplicate sensitivity observations.')
    sizes=frame.groupby(keys).dataset.nunique()
    if not (sizes==4).all():
        raise ValueError('Sensitivity summaries require all four datasets for every seed/setting.')
    values=METRICS+['training_seconds','filtering_seconds','peak_rss_mb']
    per_seed=frame.groupby(keys)[values].mean()
    per_seed.to_csv(Path(out)/'sensitivity_dataset_average_per_seed.csv')
    per_seed.groupby(['gamma','k','delta'])[values].agg(['mean','std','count']).to_csv(Path(out)/'sensitivity_across_datasets.csv')
    return True
