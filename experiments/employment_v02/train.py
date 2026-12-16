from model import np, initial, step, bins, act, forward, gradients, softmax

N=24
idx=np.arange(N)
gamma=.97

def learn(kind):
    streams=[np.random.default_rng(i) for i in range(4100,4112)]
    def sample(method,*args):
        return np.repeat(np.stack([getattr(g,method)(*args) for g in streams]),2,0)
    neural=kind!='Q'
    if neural:
        net=[sample('normal',0,.32,(8,24)),sample('normal',0,.12,(25,5 if kind=='PPO' else 4))]
        m,v=([np.zeros_like(w) for w in net] for _ in range(2))
        updates=0
        def optimize(x,h,delta):
            nonlocal updates
            updates+=1
            for j,g in enumerate(gradients(net,x,h,delta)):
                m[j]=.9*m[j]+.1*g
                v[j]=.999*v[j]+.001*g*g
                net[j]-=.002*m[j]/(1-.9**updates)/(np.sqrt(v[j]/(1-.999**updates))+1e-8)
    else:
        net=np.zeros((N,1296,4))
    if kind=='DQN':
        buf=np.zeros((N,4096,17))
        target=[w.copy() for w in net]
    episodes={'Q':540,'DQN':144,'PPO':240}[kind]
    for ep in range(episodes):
        s=initial(sample('integers',9))
        noise=sample('normal',0,1,120)
        coins=sample('random',120)
        choices=sample('integers',0,4,120)
        if kind=='DQN':
            draws=sample('random',(30,32))
        if kind=='PPO':
            traj=[]
        for t in range(120):
            if kind=='PPO':
                z=forward(net,s[:,None])[0][:,0]
                prob=softmax(z[:,:4])
                a=(prob.cumsum(1)<coins[:,t,None]).sum(1).clip(0,3)
            else:
                a=np.where(coins[:,t]<max(.06,1-1.4*ep/episodes),choices[:,t],act(kind,net,s))
            y,_=step(s,a,noise[:,t])
            reward=y[:,0]+(idx%2==0)*y[:,1]
            discount=gamma*(t<119)
            if kind=='Q':
                k=bins(s)
                net[idx,k,a]+=.12*(reward+discount*net[idx,bins(y)].max(1)-net[idx,k,a])
            elif kind=='DQN':
                n=ep*120+t
                buf[:,n%4096]=np.column_stack([s,y,a,reward,np.full(N,discount)])
                if n%4==3 and n>=127:
                    data=buf[idx[:,None],(draws[:,t//4]*min(n+1,4096)).astype(int)]
                    x=data[:,:,:7]
                    pred,h=forward(net,x)
                    goal=data[:,:,15]+data[:,:,16]*forward(target,data[:,:,7:14])[0].max(2)
                    delta=np.eye(4)[data[:,:,14].astype(int)]*np.clip(pred-goal[:,:,None],-1,1)
                    optimize(x,h,delta)
                if n%240==239:
                    target=[w.copy() for w in net]
            else:
                traj.append(np.column_stack([s,a,reward,prob[idx,a],z[:,4]]))
            s=y
        if kind=='PPO':
            data=np.stack(traj,axis=1)
            x=data[:,:,:7]
            one=np.eye(4)[data[:,:,7].astype(int)]
            value=data[:,:,10]
            adv=np.zeros_like(value)
            future=tail=0.
            for j in reversed(range(120)):
                tail=data[:,j,8]+gamma*future-value[:,j]+gamma*.95*tail
                adv[:,j]=tail
                future=value[:,j]
            goal=value+adv
            adv=(adv-adv.mean(1,keepdims=True))/(adv.std(1,keepdims=True)+1e-8)
            for _ in range(6):
                z,h=forward(net,x)
                prob=softmax(z[:,:,:4])
                ratio=(prob*one).sum(2)/data[:,:,9]
                weight=ratio*adv*np.where(adv>0,ratio<1.2,ratio>.8)
                delta=np.concatenate([(prob-one)*weight[:,:,None],.5*(z[:,:,4:]-goal[:,:,None])],2)
                optimize(x,h,delta)
    return [net] if kind=='Q' else net

if __name__=='__main__':
    import sys
    kind=sys.argv[1]
    np.savez_compressed(kind,*learn(kind))
