"""Frozen evaluation on unseen countries and demand paths."""
import csv
from economy import (np,HERE,SEEDS,MONTHS,PATHS,DATA,COUNTRIES,CASES,RULES,STRENGTH,
                     Z,C,initial,advance,scenarios,continuity,bins,matrix)

METRICS = ['employment','continuity','temp_share','renewal_gain','cost']
LABELS = ['all_jobs','permanent_only',*RULES]

def write(name, header, rows):
    with (HERE/name).open('w',newline='') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(header)
        for row in rows:
            out.writerow([round(float(x),9) if isinstance(x,(float,np.floating)) else x for x in row])


def fit_report():
    cells,diagnostic = [],[]
    for case in CASES[:5]:
        grid = scenarios(case)
        for i,params in enumerate(grid):
            yearflows = []
            for z, par in zip(Z,params):
                u,f,j,d,x,c,m = par
                prob = 100*np.linalg.matrix_power(matrix(par),12)[0,1:].sum()
                yearflows.append(prob)
                cells.append([case,COUNTRIES[i],z,c,u,f,j,d,x,m,prob])
            if case=='common':
                row = DATA[i]
                base = float(row['u24_pct'])
                u25 = float(row['u25_pct']) if row['u25_pct'] else ''
                approx = row['flow_to_job_pct_approx']
                diagnostic.append([COUNTRIES[i],base,float(row['lt24_pct']),100*j,100*u*j/(1-u),
                                   min(yearflows),max(yearflows),approx,
                                   u25,u25-base if u25!='' else ''])
    write('calibration.csv',['case','iso','z','conversion','u','temp_share','exit','common_sep',
                             'expiry','temp_hire_mix','job_at_12_pct'],cells)
    write('diagnostics.csv',['iso','unemp_pct','long_pct','monthly_exit_pct','monthly_loss_pct',
                             'job12_min_pct','job12_max_pct','eurostat_job12_approx_pct',
                             'unemp25_pct','u_change_pp'],diagnostic)


def evaluate(case,fold,q,noise,random):
    n = 2*SEEDS+len(RULES)
    pms = scenarios(case)[fold,:,None,:]
    state = initial(np.broadcast_to(pms,(n,12,PATHS,7)))
    emp = cost = 0.
    for step in range(MONTHS):
        ix = bins(state,step)[:len(q)]
        a = np.empty((n,12,PATHS),dtype=int)
        a[:len(q)] = q[np.arange(len(q))[:,None,None],ix].argmax(-1)
        a[len(q):-1] = np.arange(4)[:,None,None]
        a[-1] = random[step]
        state,fees = advance(state,pms,a,noise[step],STRENGTH.get(case,1.))
        p,t,h,b,demand = state
        assert np.all(p+t<=1) and min(s.min() for s in state)>=0
        emp = emp+p+t
        cost = cost+fees
    share = t/(p+t)
    survive = continuity(share,pms)
    extra = continuity(share,pms,.5)-survive
    raw = np.stack([100*emp/MONTHS,100*survive,100*share,100*extra,cost],-1)
    return raw.mean(2)


def main():
    fit_report()
    rng = np.random.default_rng(104004)
    noise = rng.normal(size=(MONTHS,12,PATHS))
    random = rng.integers(4,size=noise.shape)
    raw = np.empty((len(CASES),4,2*SEEDS+len(RULES),12,len(METRICS)))
    for i,iso in enumerate(COUNTRIES):
        with np.load(HERE/f'fit_{iso}.npz') as fit:
            assert fit['excluded']==i and set(fit['train_countries'])==set(range(4))-{i}
            for h,case in enumerate(CASES):
                raw[h,i] = evaluate(case,i,fit['q'],noise,random)
    np.savez_compressed(HERE/'outcomes.npz',raw=raw)
    return raw


def summarize(raw):
    by_seed = raw[:,:,:2*SEEDS].reshape(len(CASES),4,SEEDS,2,12,len(METRICS))
    means = np.concatenate([by_seed.mean(2),raw[:,:,2*SEEDS:]],axis=2)
    contrasts = by_seed[:,:,:,0] - by_seed[:,:,:,1]
    boot = np.random.default_rng(42).integers(SEEDS,size=(4,10000,SEEDS))
    cells,policies,paired,individual = [],[],[],[]
    for h,case in enumerate(CASES):
        draws = []
        for i,iso in enumerate(COUNTRIES):
            for k,name in enumerate(LABELS):
                for cell,(z,c) in enumerate(zip(Z,C)):
                    cells.append([case,iso,name,z,c,*means[h,i,k,cell]])
                policies.append([case,iso,name,*means[h,i,k].mean(0)])
            diff = contrasts[h,i].mean(1)
            for s,row in enumerate(diff):
                individual.append([case,iso,140000+1000*i+s,*row])
            draws.append(diff[boot[i]].mean(1))
        for i,iso in enumerate([*COUNTRIES,'equal_weight']):
            dist = draws[i] if i<4 else np.mean(draws,axis=0)
            delta = contrasts[h,i].mean((0,1)) if i<4 else contrasts[h].mean((0,1,2))
            lo,hi = np.percentile(dist,[2.5,97.5],axis=0)
            for j,name in enumerate(METRICS):
                paired.append([case,iso,name,delta[j],lo[j],hi[j]])
        for i,name in enumerate(LABELS):
            policies.append([case,'equal_weight',name,*means[h,:,i].mean((0,1))])
    write('policies.csv',['case','iso','policy',*METRICS],policies)
    write('paired.csv',['case','iso','metric','delta','low','high'],paired)
    write('pairs.csv',['case','iso','seed',*METRICS],individual)
    write('regimes.csv',['case','iso','policy','z','conversion',*METRICS],cells)

if __name__ == '__main__':
    summarize(main())
