
from pathlib import Path
from time import perf_counter
from dataclasses import replace
import json
import subprocess
import sys
import numpy as np
import pandas as pd
from .config import validate_config, dump_json
from .data import prepare_data
from .runner import cpu_resources, MemoryMonitor, environment
from .training import SplitTrainer
from .defence import window_filter


def worker(cfg, seed, size, scope, out):
    validate_config(cfg)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    dump_json(out / 'config.json', cfg)
    with cpu_resources(cfg['runtime']), MemoryMonitor() as memory:
        dump_json(out / 'environment.json', environment())
        data, audit = prepare_data(cfg, seed, out / 'prepared')
        allocations = [size] * len(data) if scope == 'per_client' else [size // len(data) + int(i < size % len(data)) for i in range(len(data))]
        subset = []
        for cid, (d, n) in enumerate(zip(data, allocations)):
            if n > len(d.y_train) or n < 1:
                raise ValueError(f'Profile size requests {n} train samples from client {cid}, which has {len(d.y_train)}.')
            idx = np.random.default_rng(seed + cid * 131).choice(len(d.y_train), n, replace=False)
            subset.append(replace(d, x_train=d.x_train[idx], y_train=d.y_train[idx], train_ids=d.train_ids[idx]))
        trainer = SplitTrainer(cfg, subset, seed, out)
        trained = trainer.fit()
        # One inference warm-up, then five passes. No filtering call is in this timed path.
        trainer.probabilities(0, subset[0].x_test[:1])
        previous_bs = cfg['training']['batch_size']
        cfg['training']['batch_size'] = 1
        inference = []
        for _ in range(5):
            start = perf_counter()
            count = 0
            for cid, d in enumerate(subset):
                trainer.probabilities(cid, d.x_test)
                count += len(d.y_test)
            inference.append((perf_counter() - start) * 1000 / count)
        cfg['training']['batch_size'] = previous_bs
        # Window refresh is profiled separately from inference, per client.
        windows = []
        if cfg['defence']['enabled']:
            for cid, d in enumerate(subset):
                for record in window_filter(d.x_train, cfg['defence']['k'], cfg['defence']['delta'], 1000):
                    windows.append(dict(client=cid, **record))
    valid = [r for r in windows if r['status'] == 'ok']
    record = dict(dataset=cfg['dataset'], seed=seed, defence=cfg['defence']['enabled'], size=size,
        size_scope=scope, train_samples_total=sum(allocations),
        training_seconds=trained['training_seconds'], preprocessing_seconds=audit['preprocessing_seconds'],
        filter_seconds=trained['filtering_seconds'], peak_rss_mb_sampled=memory.peak/1024**2,
        inference_ms_per_sample_mean=float(np.mean(inference)),
        window_throughput=sum(r['samples'] for r in valid)/sum(r['seconds'] for r in valid) if valid else None,
        windows=windows, status=cfg['provenance']['status'])
    dump_json(out / 'profile.json', record)
    return record


def grid(cfg, sizes, scope, output):
    """One discarded warm-up followed by five independent configured seeds, per condition."""
    import copy
    if len(cfg['seeds']) != 5:
        raise ValueError('The manuscript profile requires exactly five explicit seeds.')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for size in sizes:
        for defence in (False, True):
            condition = copy.deepcopy(cfg)
            condition['defence']['enabled'] = defence
            cfg_path = output / f'cfg_n{size}_def{int(defence)}.json'
            dump_json(cfg_path, condition)
            for index, seed in enumerate([cfg['seeds'][0]] + cfg['seeds']):
                tag = 'warmup' if index == 0 else f'run_{index}_seed_{seed}'
                target = output / f'n{size}_def{int(defence)}_{tag}'
                cmd = [sys.executable, '-m', 'split_ids.profiling', '--worker-config', str(cfg_path.resolve()),
                       '--seed', str(seed), '--size', str(size), '--scope', scope, '--out', str(target.resolve())]
                with (output / f'{target.name}.log').open('w') as log:
                    subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
                if index:
                    row = json.loads((target / 'profile.json').read_text())
                    row.pop('windows')
                    rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(output / 'profile_runs.csv', index=False)
    numeric = ['training_seconds','preprocessing_seconds','filter_seconds','peak_rss_mb_sampled',
               'inference_ms_per_sample_mean','window_throughput']
    summary = frame.groupby(['dataset','size','size_scope','defence'])[numeric].agg(['mean','std'])
    summary.to_csv(output / 'profile_mean_sd.csv')
    overhead = []
    for size in sizes:
        baseline = frame[(frame['size']==size)&~frame.defence]
        defended = frame[(frame['size']==size)&frame.defence]
        overhead.append(dict(size=size,size_scope=scope,
            training_overhead_percent=100*(defended.training_seconds.mean()/baseline.training_seconds.mean()-1),
            peak_rss_difference_mb=defended.peak_rss_mb_sampled.mean()-baseline.peak_rss_mb_sampled.mean()))
    pd.DataFrame(overhead).to_csv(output/'profile_overhead.csv',index=False)


if __name__ == '__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--worker-config',required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--size',type=int,required=True)
    p.add_argument('--scope',choices=['total','per_client'],required=True)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    worker(json.loads(Path(a.worker_config).read_text()),a.seed,a.size,a.scope,a.out)
