"""Fractional workforce. One row per economy, total workforce normalized to one."""
import numpy as np

def initial(regime):
    e,c=np.divmod(regime,3)
    return np.stack([np.full_like(e,x,dtype=float) for x in (.70,.08,.35,.60,.5)]
                    +[np.take([0.,.1,.3],e),c/2],axis=-1)

def survive(p,t,e,c):
    return .985*(p+t*e*c),.985*t*(1-e)

def step(s,a,shock,cut=False,recession=False):
    p,t,h,b,d,e,c=s.T
    p,t=survive(p,t,e,c)
    d=np.clip(.85*d+.075+.09*shock,0,1)
    demand=np.maximum(0,d-.35*recession)
    train=(a>=2)&(b>=.024)
    b=b-.024*train
    sub=(a%2==1)&(b>=.035)&(not cut)
    h=.975*h+.045*train*(1-h)
    hires=(1-p-t)*(.012+.14*h)*(.45+demand)
    p=p+hires
    t=t+(1-p-t)*.24*sub
    output=(p+t)*(.70+.6*h)*(.6+.8*demand)
    b=np.clip(b-.035*sub+.036*output,0,1)
    return np.stack([p,t,h,b,d,e,c],1),output

def bins(x):
    p,t,h,b,d,e,c=x.T
    return np.ravel_multi_index((np.digitize(p+t,[.75,.9]),np.digitize(t,[.1,.35]),
        (h>.4).astype(int),np.digitize(b,[.035,.059,.25]),(d>.5).astype(int),
        np.digitize(e,[.05,.2]),(2*c).astype(int)),(3,3,2,4,2,3,3))

def forward(net,x):
    w,v=net
    h=np.tanh(x@w[:,:-1]+w[:,None,-1])
    return h@v[:,:-1]+v[:,None,-1],h

def gradients(net,x,h,delta):
    dh=(delta@net[1][:,:-1].transpose(0,2,1))*(1-h*h)
    def grad(a,b):
        return np.concatenate([a.transpose(0,2,1)@b,b.sum(1,keepdims=True)],1)/x.shape[1]
    return [grad(x,dh),grad(h,delta)]

def softmax(z):
    p=np.exp(z-z.max(-1,keepdims=True))
    return p/p.sum(-1,keepdims=True)

def act(kind,net,s):
    if kind=='Q':
        return net[np.arange(len(s)),bins(s)].argmax(1)
    return forward(net,s[:,None])[0][:,0,:4].argmax(1)
