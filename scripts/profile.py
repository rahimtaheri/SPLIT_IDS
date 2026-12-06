import argparse
from split_ids.config import load_config
from split_ids.profiling import grid

p=argparse.ArgumentParser()
p.add_argument('--config',required=True)
p.add_argument('--sizes',type=int,nargs='+',default=[1000,5000,10000,20000])
p.add_argument('--scope',choices=['total','per_client'],required=True)
p.add_argument('--out',required=True)
a=p.parse_args()
grid(load_config(a.config),a.sizes,a.scope,a.out)
