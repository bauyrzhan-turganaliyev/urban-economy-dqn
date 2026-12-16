from run import *
rng=np.random.default_rng(42)
for i in range(1000):
    s=base.reset(rng)
    s=(*s[:2],rng.random()**3,s[3])
    a=i%4
    old=base.step(s,a,np.random.default_rng(i))
    g=np.random.default_rng(i)
    new=step(s,a,(*g.normal(0,[.007,.015,.008]),g.random()))
    np.testing.assert_allclose([*old[0],old[1]],[*new[0],new[1]],rtol=0,atol=1e-14)
print('1000 transitions passed')
