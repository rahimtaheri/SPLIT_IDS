import argparse
from split_ids.reporting import summarise, write_latex, paired_statistics, plot_no_attack, sensitivity_across_datasets

p = argparse.ArgumentParser()
p.add_argument('--root', required=True)
p.add_argument('--out', required=True)
p.add_argument('--wilcoxon-clients', type=int)
p.add_argument('--plot-no-attack', action='store_true')
a = p.parse_args()
raw, summary = summarise(a.root, a.out)
sensitivity_across_datasets(raw, a.out)
write_latex(summary, a.out + '/server_results.tex')
if a.wilcoxon_clients is not None:
    paired_statistics(a.root, a.out, a.wilcoxon_clients)
if a.plot_no_attack:
    plot_no_attack(a.root, a.out)
