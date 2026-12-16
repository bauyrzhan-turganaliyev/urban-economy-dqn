"""Monthly closed labor-force scenarios. All internal stocks are fractions."""
from pathlib import Path
import csv
import numpy as np

HERE = Path(__file__).resolve().parent
with (HERE / 'targets.csv').open() as f:
    DATA = list(csv.DictReader(f))
COUNTRIES = [row['iso'] for row in DATA]
Z = np.repeat([0., .25, .50, .75], 3)
C = np.tile([0., .5, 1.], 4)
SEEDS, MONTHS, PATHS = 24, 36, 64
CASES = ('common', 'proxy', 'proxy_low', 'proxy_high', 'duration25', 'half', 'off')
STRENGTH = {'half': .5, 'off': 0.}
RULES = ('none','subsidy','training','both','random')


def scenarios(case='common'):
    """Axes: country, regime, parameter. No fitted policy effects."""
    if case not in CASES:
        raise ValueError(case)
    out = []
    for row in DATA:
        u = float(row['u24_pct']) / 100
        long = float(row['lt25_pct' if case == 'duration25' else 'lt24_pct']) / 100
        f = .11
        if case.startswith('proxy'):
            f = (float(row['proxy_pct']) + {'proxy': 0, 'proxy_low': -1, 'proxy_high': 1}[case]) / 100
        j = -np.expm1(np.log(long)/12)
        H = j*u
        d = H/(1-u) * (1-Z*(1-C))
        x = Z*H/(f*(1-u))
        m = f*(1-Z*(1-C)) + Z
        out.append(np.stack(np.broadcast_arrays(u, f, j, d, x, C, m), axis=-1))
    params = np.array(out)
    assert params.min() >= 0 and params.max() <= 1
    assert np.max(params[...,3]+params[...,4]) <= 1
    return params


def matrix(par):
    """Row transition kernel for U, P, T at neutral demand without programs."""
    u,f,j,d,x,c,m = par
    return np.array([[1-j, j*(1-m), j*m], [d,1-d,0],
                     [d+x*(1-c),x*c,1-d-x]])


def initial(params):
    u, f = params[...,0],params[...,1]
    return (1-u)*(1-f), (1-u)*f, np.full_like(u,.35), np.full_like(u,.60), np.full_like(u,.50)


def advance(s, params, a, noise, strength=1.):
    """Exits compete. Only those unemployed at the start of a step can be hired."""
    p,t,h,b,demand = s
    j,sep,x,c,m = (params[...,i] for i in range(2,7))
    training = (a>=2) & (b>=.024)
    cash = b - .024*training
    subsidy = (a%2==1) & (cash>=.035)
    h = h + .025*(.35-h) + strength*.045*training*(1-h)
    demand = np.clip(.85*demand+.075+.09*noise,0,1)
    hires = (1-p-t)*j*(.5+demand)
    # Training affects permanent hires, subsidies affect temporary hires.
    # Neither changes hazards of jobs already held.
    to_p = hires*(1-m + .8*(h-.35))
    to_t = hires*(m + .24*strength*subsidy)
    pn = p*(1-sep) + t*x*c + to_p
    tn = t*(1-sep-x) + to_t
    output = (pn+tn)*(.70+.6*h)*(.60+.8*demand)
    bn = np.clip(cash-.035*subsidy+.036*output,0,1)
    return (pn,tn,h,bn,demand), .024*training+.035*subsidy


def continuity(f, params, coverage=0., k=12):
    """No entry to the tagged cohort. Survivors at k include conversions."""
    d,x,c = (params[...,i] for i in (3,4,5))
    p,t = 1-f,f
    for _ in range(k):
        p,t = p*(1-d)+t*x*c, t*(1-d-x+coverage*x*(1-c))
    return p+t


def bins(s, step):
    p,t,h,b,demand = s
    # Remaining horizon is coarsened into three phases.
    i = np.digitize(np.round(1-p-t,12), [.035,.05,.065,.08])
    i = i*4 + np.digitize(np.round(t/(p+t),12), [.08,.12,.17])
    i = i*3 + np.digitize(h, [.42,.54])
    i = i*4 + np.digitize(b, [.035,.059,.30])
    i = i*2 + (demand >= .5)
    return i*3 + (MONTHS-1-step)//12


STATES = 5*4*3*4*2*3
