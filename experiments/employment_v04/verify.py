"""Independent checks for stocks, competing exits, timing and matched controls."""
from economy import *
from evaluate import METRICS
from itertools import product

def test_stock():
    for case in CASES:
        grid = scenarios(case)
        for i,k in product(range(4), range(12)):
            param = grid[i,k]
            u,f,j,d,x,c,m = param
            M = matrix(param)
            assert np.min(M) >= 0
            pi = np.array([u,(1-u)*(1-f),(1-u)*f])
            np.testing.assert_allclose(M.sum(1),1,atol=1e-14)
            np.testing.assert_allclose(pi@M,pi,atol=1e-14,rtol=0)
            L = float(DATA[i]['lt25_pct' if case=='duration25' else 'lt24_pct'])/100
            np.testing.assert_allclose((1-j)**12,L,atol=1e-13,rtol=0)
            # With entries removed, the 2x2 submatrix counts only continuous spells.
            for coverage in [0,.5,1.]:
                Q = M[1:,1:].copy()
                Q[1,1] += x*(1-c)*coverage
                truth = (np.array([1-f,f]) @ np.linalg.matrix_power(Q,12)).sum()
                np.testing.assert_allclose(continuity(f,param,coverage),truth,atol=1e-13,rtol=0)
            # Exit boosts cannot hire more than the starting pool.
            assert j*1.5*(1+.8*(1-.35)+.24)<1
        s = initial(grid)
        for step in range(36):
            s,_ = advance(s,grid,np.zeros((4,12),int),0)
        np.testing.assert_allclose(s[:2],initial(grid)[:2],atol=1e-13,rtol=0)

def test_transfer():
    from train import EPISODES
    assert EPISODES == 2400
    for fold,ct in enumerate(COUNTRIES):
        with np.load(HERE/f'fit_{ct}.npz') as fit:
            assert fold == fit['excluded'] and fold not in fit['train_countries']
            assert fit['q'].shape==(SEEDS*2,STATES,4) and np.isfinite(fit['q']).all()
    raw=np.load(HERE/'outcomes.npz')['raw']
    assert raw.shape==(len(CASES),4,2*SEEDS+len(RULES),12,len(METRICS))
    assert np.isfinite(raw).all()
    assert np.all(raw[...,:3]>0) and np.all(raw[...,:3]<=100)
    assert np.min(raw[...,3:])>=-1e-12
    off=raw[CASES.index('off'),:,:,:,:4]
    np.testing.assert_allclose(off,np.broadcast_to(off[:,:1],off.shape),atol=1e-12,rtol=0)
    controls=(Z==0)|(C==1)
    np.testing.assert_allclose(raw[:,:,:,controls,3],0,atol=1e-12)
    assert np.max(raw[:,:,2*SEEDS,:,4]) == 0
    with (HERE/'paired.csv').open() as f:
        for row in csv.DictReader(f):
            if row['case']=='common' and row['iso']=='equal_weight':
                k=METRICS.index(row['metric'])
                diff=raw[0,:,:2*SEEDS:2,:,k]-raw[0,:,1:2*SEEDS:2,:,k]
                np.testing.assert_allclose(float(row['delta']),diff.mean(),atol=1e-9,rtol=0)
    print('Passed equilibrium, duration, competing risk, timing, fold, control and contrast checks.')

if __name__ == '__main__':
    test_stock()
    test_transfer()
