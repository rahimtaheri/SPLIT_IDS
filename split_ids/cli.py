import argparse
from pathlib import Path
from .config import load_config, validate_config


def main():
    p = argparse.ArgumentParser(description='SPLIT-IDS manuscript-based reconstruction')
    sub = p.add_subparsers(dest='command', required=True)
    for cmd in ('check', 'prepare', 'run', 'suite'):
        s = sub.add_parser(cmd)
        s.add_argument('--config', required=True)
        if cmd != 'check':
            s.add_argument('--out', required=True)
        if cmd == 'suite':
            s.add_argument('--name', required=True, choices=['no_attack', 'main', 'ratio', 'adaptive', 'hybrid', 'sensitivity', 'participants'])
    args = p.parse_args()
    cfg = load_config(args.config)
    validate_config(cfg)
    if args.command == 'check':
        print('Configuration is complete. This is not verification of historical settings or results.')
    elif args.command == 'prepare':
        from .data import prepare_data
        for seed in cfg['seeds']:
            target = Path(args.out) / f'seed_{seed}'
            if target.exists():
                raise FileExistsError(target)
            prepare_data(cfg, seed, target)
    elif args.command == 'run':
        from .runner import run_once
        for seed in cfg['seeds']:
            run_once(cfg, seed, Path(args.out) / f'seed_{seed}')
    else:
        from .experiments import run_suite
        run_suite(cfg, args.name, args.out)


if __name__ == '__main__':
    main()
