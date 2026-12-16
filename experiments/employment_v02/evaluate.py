import csv
from model import np,step,initial,bins,forward,survive
R=9*64
fields=['employment','retention','temporary_share','budget','output','continue','withdraw','recession_continue','recession_withdraw']
thresholds=[0,.05,.15,.3,.5]

def simulate(kind,seed):
    rng=np.random.default_rng(seed)
    noise=rng.normal(size=(180,R))
    random=rng.integers(4,size=(180,R))
    if kind=='rules':
        n=5+len(thresholds)
        def policy(s,t):
            a=np.empty((n,R),int)
            a[:4]=np.arange(4)[:,None]
            a[4]=random[t]
            a[5:]=2+(s[5*R:,3].reshape(-1,R)>=np.array(thresholds)[:,None])
            return a.ravel()
    else:
        n=24
        with np.load(kind+'.npz') as f:
            net=list(f.values())
        def policy(s,t):
            if kind=='Q':
                z=net[0][np.arange(n)[:,None],bins(s).reshape(n,R)]
            else:
                z=forward(net,s.reshape(n,R,7))[0][:,:,:4]
            return z.argmax(-1).ravel()
    s=initial(np.tile(np.repeat(np.arange(9),64),n))
    def avg(a):
        return a.reshape(n,9,64).mean(2)
    emp=out=0
    for t in range(120):
        s,o=step(s,policy(s,t),np.tile(noise[t],n))
        emp+=avg(s[:,0]+s[:,1])/120
        out+=avg(o)/120
    p,tmp,_,b,_,e,c=s.T
    total=p+tmp
    share=tmp/total
    for _ in range(12):
        p,tmp=survive(p,tmp,e,c)
    ret=(p+tmp)/total
    np.testing.assert_allclose(ret,.985**12*(1-share*(1-c)*(1-(1-e)**12)),atol=1e-12)
    results=[100*emp,100*avg(ret),100*avg(share),avg(b),out]
    for recession in [False,True]:
        for cut in [False,True]:
            y=s.copy()
            late=0
            for t in range(120,180):
                y,_=step(y,policy(y,t),np.tile(noise[t],n),cut,recession and t<132)
                late+=avg(y[:,0]+y[:,1])/60
            results.append(100*late)
    return np.stack(results,2)

def run():
    val=simulate('rules',71001)
    best=5+val[5:,:,0].mean(1).argmax()
    print('threshold',thresholds[best-5])
    boot=np.random.default_rng(42).integers(12,size=(10000,12))
    with open('results.csv','w') as raw,open('contrasts.csv','w') as table:
        writer=csv.writer(raw)
        summary=csv.writer(table)
        writer.writerow(['algorithm','objective','seed','expiry','conversion']+fields)
        summary.writerow(['algorithm','regime','metric','mean_delta','lo','hi'])
        for kind in ['rules','Q','DQN','PPO']:
            data=simulate(kind,81001)
            labels=['none','subsidy','training','both','random']+['threshold'+str(v) for v in thresholds]
            for i,arr in enumerate(data):
                rule=kind=='rules'
                for j,row in enumerate(arr):
                    writer.writerow([kind,labels[i] if rule else ['employment','permanent'][i%2],
                                     '' if rule else 4100+i//2,[0,.1,.3][j//3],j%3/2,*row])
            if kind=='rules':
                print(data[[0,1,2,3,4,best]].mean(1).round(2))
                continue
            d=data[::2]-data[1::2]
            print(kind,data.reshape(12,2,9,-1).mean((0,2)).round(2))
            for j in range(-1,9):
                x=d.mean(1) if j<0 else d[:,j]
                lo,hi=np.percentile(x[boot].mean(1),[2.5,97.5],axis=0)
                for k,metric in enumerate(fields):
                    summary.writerow([kind,'all' if j<0 else j,metric,x[:,k].mean(),lo[k],hi[k]])
                if j<0:
                    print('delta / low / high',np.stack([x.mean(0),lo,hi]).round(3))
if __name__=='__main__':
    run()
