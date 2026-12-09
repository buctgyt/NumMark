"""Plot saved scores, explicitly marking interpretation issues found in review."""
import json
import math
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/rp1_htru2_robustness_review_20261115_v3'
DATA = json.loads((ROOT / 'reports/rp1_htru2_robustness_20261115_v2/main_results.json').read_text())
(OUT / 'figures').mkdir(exist_ok=True)
for attack, xlabel in [('delete_random', 'Deleted records (%)'), ('noise', 'Noise SD / reference SD'), ('quantization', 'Rounding step / reference SD')]:
    for zero, kind in [(False, 'modified'), (True, 'zero')]:
        methods = list(dict.fromkeys(r['method'] for r in DATA if r['zero'] == zero))
        cols = 3 if zero else 4
        fig, axes = plt.subplots(math.ceil(len(methods)/cols), cols, figsize=(14, 3.1*math.ceil(len(methods)/cols)), squeeze=False, sharey=True)
        for ax, m in zip(axes.flat, methods):
            rows = sorted([r for r in DATA if r['method'] == m and r['attack'] in [attack, 'baseline']], key=lambda r:r['level'])
            issue = attack == 'delete_random' and m in ['QIM-grouped64-v2', 'NSHGW-k1-v7']
            feature = m == 'CuiXu2020-k1-v7'
            xx = [r['level']*(100 if attack == 'delete_random' else 1) for r in rows]
            ax.plot(xx, [r['recovery']['ber'] for r in rows], 'o--' if issue else 'o-', color='#b04431' if issue else '#ac751d' if feature else '#175e91', linewidth=1.4, markersize=4)
            title = m.replace('-k1-v7', '').replace('-k1-v8', '').replace('-k1-v9', '').replace('-lattice64-v1', '').replace('-lattice64', '')
            ax.set_title(f'{title} ({rows[0]["information_bits"]} bits)', fontsize=10)
            if issue:
                ax.text(.03, .92, 'Mapping drift: diagnostic only', transform=ax.transAxes, fontsize=8, color='#a23625')
            elif feature:
                ax.text(.03, .92, 'Original feature = all zeros', transform=ax.transAxes, fontsize=8, color='#876017')
            ax.set_ylim(-.03, 1.08); ax.set_yticks([0, .25, .5, .75, 1]); ax.grid(alpha=.25)
            if attack == 'delete_random':
                ax.set_xticks([0, 10, 30, 50, 70, 90])
            else:
                ax.set_xscale('symlog', linthresh=.001)
                ax.set_xticks([0, .001, .01, .1]); ax.set_xticklabels(['0', '.001', '.01', '.1'])
            ax.set_xlabel(xlabel, fontsize=8); ax.set_ylabel('BER', fontsize=9); ax.tick_params(labelsize=8)
        for ax in list(axes.flat)[len(methods):]:
            ax.set_visible(False)
        fig.suptitle('HTRU2 / fixed configurations / single execution per condition', fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, .97])
        fig.savefig(OUT / 'figures' / f'{attack}_{kind}.png', dpi=180)
        fig.savefig(OUT / 'figures' / f'{attack}_{kind}.pdf')
        plt.close(fig)
