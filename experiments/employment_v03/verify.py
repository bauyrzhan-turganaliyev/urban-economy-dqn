"""Accounting tests and independent checks of archived results."""
import numpy as np
from experiment import ALGS, HERE, METRICS, OPTIONS, renewal_step, old
from summarize import load


def test_transitions():
    rng = np.random.default_rng(413)
    x = old.initial(np.arange(900) % 9)
    x[:, 3] = rng.uniform(0, .08, len(x))
    cohort = x[:, 0], x[:, 1]
    for cut in (False, True):
        for stress in (False, True):
            a = rng.integers(4, size=len(x))
            z = rng.normal(size=len(x))
            y = renewal_step(x, cohort, a, z, cut, stress, 0, .1)[0]
            np.testing.assert_array_equal(y, old.step(x, a, z, cut, stress)[0])
    # Small cash balance, no conversion, all contracts due, hiring switched off.
    x = np.array([[.2, .4, .4, .01, .5, 1., 0.]])
    cohort = x[:, 0], x[:, 1]
    y, (cp, ct), converted, spent, _ = renewal_step(
        x, cohort, np.array([3]), np.array([0.]), True, False, 1., .1)
    np.testing.assert_allclose([ct[0], cp[0], spent[0], converted[0]], [.1,.197,.01,0])
    # All temporary jobs convert, and no new hire can enter the original cohort.
    x[:, 6] = 1.
    x[:, 3] = 1.
    y, (cp, ct), converted, spent, _ = renewal_step(
        x, cohort, np.array([1]), np.array([0.]), False, False, 1., .1)
    np.testing.assert_allclose([ct[0], cp[0], spent[0], converted[0]], [0,.591,0,.394])
    assert y[0,1] > 0 and y[0,0] > cp[0]


def test_results():
    # Matrix power computes the cohort's uncapped survival independently of simulation.
    for kind in ALGS:
        data = load(kind)
        n = 5 if kind == 'rules' else 24
        assert data.shape == (n, 9, 2, 2, 7, len(METRICS))
        assert np.isfinite(data).all()
        assert np.all(data[...,4] <= data[...,5] + 1e-12)
        for j in range(9):
            e, c = [0,.1,.3][j//3], (j%3)/2
            f = data[:,j,0,0,0,0]/100
            for oi,(r,_) in enumerate(OPTIONS):
                transition = .985*np.array([[1.,e*c],[0.,1-e+r*e*(1-c)]])
                predicted = 100*(np.linalg.matrix_power(transition,12) @ np.array([1-f,f])).sum(0)
                block = data[:,j,:,:,oi,:]
                np.testing.assert_allclose(block[...,6]-predicted[:,None,None],0,atol=1e-10)
                assert np.all(block[...,1] <= block[...,6]+1e-10)
                if oi == 0 or e == 0 or c == 1:
                    np.testing.assert_allclose(block[...,1],block[...,6],atol=1e-10,rtol=0)
                    assert np.max(block[...,4]) == 0
    # Reconstruct the primary contrast using no action data after step 120.
    q = load('Q')
    np.testing.assert_allclose(q[...,1],q[...,6],rtol=0,atol=1e-10)
    observed = (q[:,:,0,0,2,1]-q[:,:,0,0,0,1]).mean(1)
    print('Q primary paired contrast',np.mean(observed[::2]-observed[1::2]))
    print('Passed transition, cohort, budget and analytic checks.')


if __name__ == '__main__':
    test_transitions()
    test_results()
