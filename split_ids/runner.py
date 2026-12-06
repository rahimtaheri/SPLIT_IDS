
from contextlib import contextmanager
from pathlib import Path
import copy
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import threading
from time import perf_counter
import numpy as np
import psutil
import torch
from threadpoolctl import threadpool_limits
from .config import validate_config, dump_json
from .data import prepare_data
from .training import SplitTrainer


class MemoryMonitor:
    def __init__(self):
        self.peak = 0
        self.stop_event = threading.Event()
    def __enter__(self):
        process = psutil.Process()
        def sample():
            while not self.stop_event.is_set():
                self.peak = max(self.peak, process.memory_info().rss)
                self.stop_event.wait(.01)
        self.worker = threading.Thread(target=sample, daemon=True)
        self.worker.start()
        return self
    def __exit__(self, *args):
        self.stop_event.set()
        self.worker.join()


@contextmanager
def cpu_resources(spec):
    torch.set_num_threads(spec['threads'])
    proc = psutil.Process()
    original_affinity = None
    if spec['one_core_affinity']:
        if not hasattr(proc, 'cpu_affinity'):
            raise RuntimeError('CPU affinity is unavailable. Use Linux or explicitly disable this setting.')
        original_affinity = proc.cpu_affinity()
        proc.cpu_affinity([original_affinity[0]])
    try:
        with threadpool_limits(limits=spec['threads']):
            yield
    finally:
        if original_affinity is not None:
            proc.cpu_affinity(original_affinity)


def environment():
    versions = {}
    for name in ('torch', 'numpy', 'pandas', 'scikit-learn', 'imbalanced-learn', 'scipy', 'flwr', 'psutil', 'PyYAML'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = 'not_installed'
    return dict(python=platform.python_version(), platform=platform.platform(), packages=versions,
                device='cpu', affinity=psutil.Process().cpu_affinity() if hasattr(psutil.Process(), 'cpu_affinity') else 'unavailable')


def pairing_signature(cfg):
    c = copy.deepcopy(cfg)
    c.pop('_config_path', None)
    c['defence'] = {}  # density settings affect only the treatment, not the matched baseline.
    return hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()


def run_once(cfg, seed, out):
    validate_config(cfg)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    dump_json(out / 'config.json', cfg)
    with cpu_resources(cfg['runtime']), MemoryMonitor() as monitor:
        dump_json(out / 'environment.json', environment())
        start = perf_counter()
        data, audit = prepare_data(cfg, seed, out / 'prepared')
        trainer = SplitTrainer(cfg, data, seed, out)
        result = trainer.fit()
        result['preprocessing_seconds'] = audit['preprocessing_seconds']
        result['end_to_end_seconds'] = perf_counter() - start
        result['source_sha256'] = audit['source_sha256']
        result['split_sha256'] = hashlib.sha256((out / 'prepared/split_manifest.csv').read_bytes()).hexdigest()
        result['pairing_signature'] = pairing_signature(cfg)
    result['peak_rss_bytes_sampled'] = monitor.peak
    result['memory_measurement'] = 'process RSS sampled every 10 ms; not allocator-only or system-wide memory'
    dump_json(out / 'result.json', result)
    return result
