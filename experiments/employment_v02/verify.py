from model import np,initial,step,forward,gradients
from evaluate import simulate
rng=np.random.default_rng(99)
s=initial(np.arange(900)%9)
for _ in range(180):
    shock=rng.normal(size=len(s))
    a=rng.integers(4,size=len(s))
    y,_=step(s,a,shock,True)
    np.testing.assert_array_equal(y,step(s,a//2*2,shock)[0])
    s,_=step(s,a,shock)
    assert (s[:,:2].sum(1)<=1+1e-12).all() and s.min()>=0 and s.max()<=1
d=simulate('rules',81001)
np.testing.assert_allclose(d[:,[0,1,2,5,8],1],100*.985**12)
np.testing.assert_allclose(d[[0,2],:,5],d[[0,2],:,6])
np.testing.assert_array_equal(d[3],d[5])
net=[rng.normal(size=(1,8,3)),rng.normal(size=(1,4,4))]
x=rng.normal(size=(1,5,7))
z,h=forward(net,x)
delta=rng.normal(size=z.shape)
for w,grad in zip(net,gradients(net,x,h,delta)):
    for i in np.ndindex(w.shape):
        w[i]+=1e-6
        plus=forward(net,x)[0]
        w[i]-=2e-6
        minus=forward(net,x)[0]
        w[i]+=1e-6
        np.testing.assert_allclose(((plus-minus)*delta).sum()/1e-5,grad[i],atol=1e-7)
print('Integrity checks passed')
