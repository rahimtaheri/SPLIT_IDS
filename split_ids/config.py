"""Configuration validation"""
from copy import deepcopy
from pathlib import Path
import json
import yaml


def load_config(path):
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding='utf-8'))
    cfg['_config_path'] = str(path.resolve())
    return cfg


def validate_config(cfg, require_data=True):
    required = ['dataset', 'data', 'partition', 'preprocessing', 'training',
                'attack', 'defence', 'runtime', 'seeds', 'provenance']
    for key in required:
        if key not in cfg:
            raise ValueError(f'Missing configuration section: {key}')
    unresolved = []
    def walk(value, prefix=''):
        if isinstance(value, dict):
            for k, v in value.items():
                walk(v, f'{prefix}.{k}' if prefix else k)
        elif isinstance(value, list):
            for i, v in enumerate(value):
                walk(v, f'{prefix}[{i}]')
        elif value is None:
            unresolved.append(prefix)
    walk({k: cfg[k] for k in required})
    if unresolved:
        raise ValueError('Resolve these settings explicitly before execution: ' + ', '.join(unresolved))
    if not cfg['provenance']['choices_reviewed']:
        raise ValueError('Review docs/PROTOCOL_DECISIONS.md, then set choices_reviewed: true.')
    if cfg['provenance']['status'] not in ('reconstruction', 'synthetic_demo'):
        raise ValueError('This package supports reconstruction or synthetic_demo status only.')
    if not cfg['seeds'] or len(set(cfg['seeds'])) != len(cfg['seeds']):
        raise ValueError('Supply distinct integer seeds.')
    if any(not isinstance(s, int) or s < 0 for s in cfg['seeds']):
        raise ValueError('Seeds must be non-negative integers.')
    tr, part, atk, de = (cfg[k] for k in ('training', 'partition', 'attack', 'defence'))
    if part['clients'] < 1:
        raise ValueError('clients must be positive.')
    if part['mode'] not in ('random', 'manifest'):
        raise ValueError('partition.mode must be random or manifest.')
    if part['mode'] == 'manifest' and not part['manifest']:
        raise ValueError('Manifest partitioning requires a CSV manifest path.')
    if abs(sum(part['fractions']) - 1) > 1e-9 or any(v <= 0 for v in part['fractions']):
        raise ValueError('Three positive train/validation/test fractions must sum to one.')
    if len(part['fractions']) != 3:
        raise ValueError('Supply train, validation, test fractions.')
    if tr['client_order'] not in ('fixed', 'random_each_epoch'):
        raise ValueError('Unsupported client order.')
    if tr['epochs'] < 1 or tr['patience'] < 1 or tr['batch_size'] < 1 or tr['learning_rate'] <= 0:
        raise ValueError('Invalid training hyperparameters.')
    if tr['weight_decay'] < 0:
        raise ValueError('weight_decay cannot be negative.')
    if not 0 < tr['threshold'] < 1:
        raise ValueError('Prediction threshold must be between zero and one.')
    if atk['mode'] not in ('none', 'clp', 'rlf', 'adaptive', 'hybrid'):
        raise ValueError('Unsupported attack mode.')
    if not 0 <= atk['compromised_clients'] <= part['clients']:
        raise ValueError('Invalid compromised client count.')
    if not 0 <= atk['gamma'] <= 1:
        raise ValueError('gamma must be in [0,1].')
    if atk['mode'] != 'none' and atk['compromised_clients'] == 0:
        raise ValueError('An attack requires compromised clients.')
    if atk['mode'] == 'none' and atk['compromised_clients'] != 0:
        raise ValueError('No attack must have zero compromised clients.')
    if not 0 <= atk['start_epoch'] < tr['epochs']:
        raise ValueError('start_epoch is zero-based and must precede the final epoch.')
    if atk['selection'] not in ('first', 'random'):
        raise ValueError('Attacker selection must be first or random.')
    if atk['interval'] < 1 or not 0 <= atk['gamma_min'] <= atk['gamma'] <= atk['gamma_max'] <= 1:
        raise ValueError('Invalid adaptive schedule.')
    if atk['eta'] < 0 or atk['epsilon'] < 0:
        raise ValueError('eta and epsilon cannot be negative.')
    if atk['noise'] != 'uniform_linf':
        raise ValueError('Implemented hybrid noise: uniform_linf; historical choice is unconfirmed.')
    if de['k'] < 1 or de['delta'] < 0:
        raise ValueError('Invalid LOF parameters.')
    if de['timing'] not in ('after_smote_before_attack', 'after_attack'):
        raise ValueError('Unsupported defence timing.')
    if de['scope'] != 'all_clients':
        raise ValueError('DensOut runs on all clients and does not use attacker identities.')
    pp = cfg['preprocessing']
    if pp['scaler_scope'] not in ('local', 'pooled_train'):
        raise ValueError('Unsupported scaler scope.')
    if pp['single_class_smote'] not in ('error', 'skip') or pp['smote_k_neighbors'] < 1:
        raise ValueError('Invalid SMOTE settings.')
    ratio = pp['smote_ratio']
    if not (ratio == 'auto' or isinstance(ratio, (int, float)) and 0 < ratio <= 1):
        raise ValueError('smote_ratio must be auto or a minority/majority ratio in (0,1].')
    if cfg['runtime']['transport'] not in ('local', 'flower_records'):
        raise ValueError('Unsupported transport.')
    if cfg['runtime']['threads'] < 1:
        raise ValueError('threads must be positive.')
    if require_data and not cfg['data']['csv']:
        raise ValueError('Supply data.csv.')
    if cfg['data']['max_rows'] < 0:
        raise ValueError('max_rows cannot be negative.')
    return cfg


def dump_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def override(cfg, **kwargs):
    result = deepcopy(cfg)
    for key, value in kwargs.items():
        section, field = key.split('__', 1)
        result[section][field] = value
    return result
