import numpy as np
import base, csv
N,T,H=40,120,60
names=['Employment Q','Composite Q','None','Subsidy','Training','Both','Random','Heuristic']

def step(s,a,z):
    u,m,b,d=s
    cost=np.take([0.,.028,.022,.05],a)
    ok=b>=cost
    cost=cost*ok
    a=a*ok
    m1=np.clip(m+.012-.065*(a>=2)+z[1],0,1)
    u1=np.clip(u+.012-.010*d+.014*m1-.030*u-.022*(1-.55*m)*(a%2)+z[0],.01,.29)
    b1=np.clip(b+.026*(1-u1)+.008*d-cost+z[2],0,1)
    d1=np.where(z[3]<.15,-1,np.where(z[3]>.85,1,d))
    return (u1,m1,b1,d1),1-u1-.30*m1-.35*cost-.30*np.maximum(0,.2-b1)

def key(s):
    u,m,b,d=s
    return (((np.minimum(5,(20*u).astype(int))*5+np.minimum(4,(5*m).astype(int)))*5+
             np.minimum(4,(5*b).astype(int)))*3+d.astype(int)+1)

def train(seed):
    streams=[np.random.default_rng(seed+j) for j in range(N//2)]
    q=np.zeros((N,450,4))
    i=np.arange(N)
    for k in range(1200):
        s=np.array([base.reset(g) for g in streams]).repeat(2,axis=0).T
        x=key(s)
        noise=np.stack([g.normal(size=(T,3)) for g in streams],-1).repeat(2,axis=2)*np.array([.007,.015,.008])[None,:,None]
        draws=np.stack([g.random((T,2)) for g in streams],-1).repeat(2,axis=2)
        explore=np.stack([g.integers(4,size=T) for g in streams],-1).repeat(2,axis=1)
        for t in range(T):
            a=np.where(draws[t,0]<max(.04,1-k/900),explore[t],q[i,x].argmax(1))
            s,r=step(s,a,(*noise[t],draws[t,1]))
            y=key(s)
            reward=np.where(i%2==0,1-s[0],r)
            q[i,x,a]+=.09*(reward+.97*(t<T-1)*q[i,y].max(1)-q[i,x,a])
            x=y
    return q

def evaluate(q,cut):
    rng=np.random.default_rng(55001)
    s=np.broadcast_to(np.array([base.reset(rng) for _ in range(100)]).T[:,None,:],(4,N+6,100))
    trace=[]
    for t in range(T+H):
        u,m,b,d=s
        a=np.zeros_like(u,dtype=int)
        a[:N]=q[np.arange(N)[:,None],key(s)[:N]].argmax(-1)
        a[N:N+4]=np.arange(4)[:,None]
        a[-2]=rng.integers(4,size=100)
        a[-1]=np.select([b[-1]<.23,(u[-1]>.16)&(m[-1]>.48)&(b[-1]>.5),m[-1]>.45,u[-1]>.12],[0,3,2,1],0)
        if cut and t>=T:
            a=a//2*2
        z=rng.normal(size=(3,100))*np.array([.007,.015,.008])[:,None]
        s,r=step(s,a,(*z,rng.random(100)))
        trace.append(np.stack([s[0]*100,r,s[2]]))
    return np.array(trace)

def report(q):
    c,w=evaluate(q,False),evaluate(q,True)
    assert np.array_equal(c[:T],w[:T])
    assert np.array_equal(c[:,:,N:N+4:2],w[:,:,N:N+4:2])
    pre=c[:T,0].mean((0,2))
    post=w[T:,0].mean((0,2))
    keep=c[T:,0].mean((0,2))
    data=np.stack([pre,post,keep,post-keep,c[:T,1].mean((0,2)),c[:T,2].mean((0,2))],1)
    with open('results.csv','w') as f:
        out=csv.writer(f)
        out.writerow(['policy','train_seed','pre_u_pct','withdraw_u_pct','continue_u_pct','withdraw_effect_pp','pre_score','pre_budget'])
        for i,row in enumerate(data):
            out.writerow([names[i%2 if i<N else i-N+2],3100+i//2 if i<N else '',*row])
    groups=[slice(0,N,2),slice(1,N,2)]+[slice(j,j+1) for j in range(N,N+6)]
    for name,g in zip(names,groups):
        print(name,data[g].mean(0).round(3))
    diff=data[:N:2]-data[1:N:2]
    boot=diff[np.random.default_rng(42).integers(N//2,size=(10000,N//2))].mean(1)
    print('Q difference',diff.mean(0).round(3),np.percentile(boot,[2.5,97.5],axis=0).round(3))
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4.4),sharey=True)
    for ax,v,title in zip(axes,[c,w],['Continued access','Subsidies withdrawn after step 120']):
        for j,color in zip([0,1,5,7],['#bc5020','#08686d','#6654b0','#707983']):
            ax.plot(np.arange(1,T+H+1),v[:,0,groups[j]].mean((1,2)),color=color,label=names[j])
        ax.axvspan(120.5,180,color='#829aac',alpha=.13)
        ax.set(title=title,xlabel='Simulation step',xlim=(1,180),ylim=(0,30))
        ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Mean unemployment (%)')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4)
    fig.tight_layout(rect=(0,.08,1,1))
    fig.savefig('paths.png',dpi=180)

if __name__=='__main__':
    report(train(3100))
