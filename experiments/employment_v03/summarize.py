"""Generate paired-seed contrasts, cell summaries and a compact replication figure."""
import csv
import numpy as np
from experiment import ALGS, HERE, METRICS, OPTIONS, RULES

def load(kind):
    with np.load(HERE / (kind + '_outcomes.npz')) as src:
        return src['outcomes']

def interval(samples, boot):
    lo, hi = np.percentile(samples[boot].mean(1), [2.5, 97.5])
    return samples.mean(), lo, hi

def summarize():
    boot = np.random.default_rng(42).integers(12, size=(10000, 12))
    with (HERE/'cells.csv').open('w',newline='') as f, (HERE/'paired.csv').open('w',newline='') as g:
        cells, paired = csv.writer(f), csv.writer(g)
        cells.writerow(['algorithm','reward_or_rule','expiry','conversion','recession','new_hiring','coverage','price_mult',*METRICS])
        paired.writerow(['algorithm','recession','new_hiring','coverage','price_mult','gain_all','gain_permanent','delta','low','high','delta_late_employment','delta_conversions'])
        for kind in ALGS:
            data = load(kind)
            if kind == 'rules':
                labels, group = RULES, data
            else:
                labels = ['all','permanent']
                group = data.reshape(12,2,*data.shape[1:]).mean(0)
            for i, label in enumerate(labels):
                for j, stress, hire, oi in np.ndindex(9,2,2,len(OPTIONS)):
                    cells.writerow([kind,label,[0,.1,.3][j//3],j%3/2,stress,hire,*OPTIONS[oi],
                                    *group[i,j,stress,hire,oi].round(9)])
            means = data.mean(1)
            print(kind, 'primary rows, columns per METRICS')
            print(group.mean(1)[:,0,0,[0,2]].round(4))
            if kind == 'rules':
                continue
            for stress, hire, oi in np.ndindex(2,2,len(OPTIONS)):
                gain = means[:,stress,hire,oi]-means[:,stress,hire,0]
                delta = gain[::2]-gain[1::2]
                row = [kind,stress,hire,*OPTIONS[oi],gain[::2,1].mean(),gain[1::2,1].mean(),
                       *interval(delta[:,1],boot),delta[:,3].mean(),delta[:,2].mean()]
                paired.writerow(row)
                if (stress,hire,oi)==(0,0,2):
                    print('PRIMARY SETTINGS',row)

if __name__ == '__main__':
    summarize()
