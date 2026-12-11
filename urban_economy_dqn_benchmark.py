"""Neural DQN baseline on the same stylized urban economy as the Q-table.
AI-assisted prototype, NumPy implementation, independent training/evaluation
seeds. No PyTorch dependency or real-world economic claim.
"""
import json
from pathlib import Path
import numpy as np
from urban_economy_rl_benchmark import reset, step, heuristic, evaluate, SEEDS, HORIZON, TEST_EPISODES

TRAIN_EPISODES = 800
BATCH = 64
CAPACITY = 20000
GAMMA = .97
TARGET_SYNC = 250
LEARNING_RATE = .001

def features(s):
    u,m,b,d = s
    return np.array([u/.29,m,b,d], dtype=np.float64)

class Network:
    def __init__(self,rng):
        self.p=[rng.normal(0,np.sqrt(2/4),(4,32)),np.zeros(32),
                rng.normal(0,np.sqrt(2/32),(32,32)),np.zeros(32),
                rng.normal(0,np.sqrt(2/32),(32,4)),np.zeros(4)]
        self.m=[np.zeros_like(p) for p in self.p]
        self.v=[np.zeros_like(p) for p in self.p]
        self.t=0
    def forward(self,x):
        w1,b1,w2,b2,w3,b3=self.p
        z1=x@w1+b1; h1=np.maximum(z1,0)
        z2=h1@w2+b2; h2=np.maximum(z2,0)
        return h2@w3+b3,(x,z1,h1,z2,h2)
    def fit(self,x,actions,y):
        q,(x,z1,h1,z2,h2)=self.forward(x)
        delta=q[np.arange(len(x)),actions]-y
        grad=np.zeros_like(q)
        grad[np.arange(len(x)),actions]=np.clip(delta,-1,1)/len(x)
        w1,b1,w2,b2,w3,b3=self.p
        g3=h2.T@grad; gb3=grad.sum(axis=0)
        dz2=(grad@w3.T)*(z2>0)
        g2=h1.T@dz2; gb2=dz2.sum(axis=0)
        dz1=(dz2@w2.T)*(z1>0)
        g1=x.T@dz1; gb1=dz1.sum(axis=0)
        self.t+=1
        for i,g in enumerate((g1,gb1,g2,gb2,g3,gb3)):
            self.m[i]=.9*self.m[i]+.1*g
            self.v[i]=.999*self.v[i]+.001*g*g
            mh=self.m[i]/(1-.9**self.t)
            vh=self.v[i]/(1-.999**self.t)
            self.p[i]-=LEARNING_RATE*mh/(np.sqrt(vh)+1e-8)
    def copy_from(self,other):
        self.p=[a.copy() for a in other.p]

def train(seed):
    rng=np.random.default_rng(seed)
    online=Network(rng); target=Network(rng); target.copy_from(online)
    xbuf=np.zeros((CAPACITY,4)); nbuf=np.zeros_like(xbuf)
    abuf=np.zeros(CAPACITY,dtype=int); rbuf=np.zeros(CAPACITY); dbuf=np.zeros(CAPACITY)
    n=0
    returns=[]
    for ep in range(TRAIN_EPISODES):
        s=reset(rng)
        total_reward=0.0
        epsilon=max(.08,.95*(1-ep/(TRAIN_EPISODES*.8)))
        for t in range(HORIZON):
            x=features(s)
            a=int(rng.integers(4)) if rng.random()<epsilon else int(np.argmax(online.forward(x[None,:])[0][0]))
            ns,r=step(s,a,rng)
            total_reward += r
            j=n%CAPACITY
            xbuf[j]=x; nbuf[j]=features(ns); abuf[j]=a; rbuf[j]=r; dbuf[j]=float(t==HORIZON-1)
            n+=1
            if n>1000 and n%4==0:
                ids=rng.choice(min(n,CAPACITY),BATCH,replace=False)
                qn=target.forward(nbuf[ids])[0]
                y=rbuf[ids]+GAMMA*(1-dbuf[ids])*np.max(qn,axis=1)
                online.fit(xbuf[ids],abuf[ids],y)
            if n%TARGET_SYNC==0:
                target.copy_from(online)
            s=ns
        returns.append(total_reward)
    return online, returns

def main():
    rows=[]
    histories={}
    for seed in SEEDS:
        model,history=train(seed)
        histories[str(seed)]=history
        es=200000+seed
        r,u=evaluate(es,lambda s:int(np.argmax(model.forward(features(s)[None,:])[0][0])))
        b,bu=evaluate(es,heuristic)
        row={"seed":seed,"evaluation_seed":es,"mean_reward_dqn":float(r.mean()),"mean_reward_baseline":float(b.mean()),"mean_unemployment_dqn":float(u.mean()),"mean_unemployment_baseline":float(bu.mean())}
        rows.append(row); print(row,flush=True)
    a=np.array([r["mean_reward_dqn"] for r in rows]); b=np.array([r["mean_reward_baseline"] for r in rows])
    result={"scope":"AI-assisted synthetic benchmark, not empirical or manuscript results","algorithm":"DQN, NumPy MLP (4-32-32-4), replay buffer, target network, Huber loss and Adam","training_episodes_per_seed":TRAIN_EPISODES,"test_episodes_per_seed":TEST_EPISODES,"n_seeds":len(SEEDS),"episode_steps":HORIZON,"mean_reward_dqn":float(a.mean()),"mean_reward_baseline":float(b.mean()),"std_seed_means_dqn":float(a.std(ddof=1)),"std_seed_means_baseline":float(b.std(ddof=1)),"relative_reward_change_percent":float(100*(a.mean()/b.mean()-1)),"results_by_seed":rows}
    out=Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    (out / "urban_economy_dqn_results.json").write_text(json.dumps(result,indent=2)+"\n")
    (out / "dqn_training_rewards.json").write_text(json.dumps(histories)+"\n")
    print(json.dumps(result,indent=2),flush=True)
if __name__=="__main__":
    main()
