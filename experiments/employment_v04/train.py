"""Four folds. Adjacent table indices identify paired objectives."""
from economy import np, HERE, SEEDS, MONTHS, COUNTRIES, STATES, initial, scenarios, advance, bins

EPISODES = 2400

def train(fold):
    pairs = [np.random.default_rng(140000 + 1000*fold + k) for k in range(SEEDS)]
    available = np.delete(np.arange(len(COUNTRIES)),fold)
    table = np.zeros((2*SEEDS,STATES,4))
    ids = np.arange(len(table))
    def samples(method,*args):
        return np.repeat(np.stack([getattr(g,method)(*args) for g in pairs]),2,axis=0)
    countries = available[samples('integers',0,3,EPISODES)]
    assert not np.any(countries==fold)
    cells = samples('integers',0,12,EPISODES)
    noise = samples('standard_normal',(EPISODES,MONTHS))
    explore = samples('random',(EPISODES,MONTHS))
    random_action = samples('integers',0,4,(EPISODES,MONTHS))
    env = scenarios()
    for ep in range(EPISODES):
        params = env[countries[:,ep],cells[:,ep]]
        state = initial(params)
        key = bins(state,0)
        epsilon = max(.08,1.-ep/(.8*EPISODES))
        for step in range(MONTHS):
            a = np.where(explore[:,ep,step]<epsilon,random_action[:,ep,step],
                         table[ids,key].argmax(1))
            state,_ = advance(state,params,a,noise[:,ep,step])
            p,t = state[:2]
            # Subtract a constant from both rewards over a fixed horizon.
            target = p + (ids%2==0)*t - 1
            if step+1 < MONTHS:
                new_key = bins(state,step+1)
                target += .97*table[ids,new_key].max(1)
            table[ids,key,a] += .12*(target-table[ids,key,a])
            if step+1 < MONTHS:
                key = new_key
    np.savez_compressed(HERE/('fit_'+COUNTRIES[fold]+'.npz'),q=table,
                        train_countries=available, excluded=fold)
    print('Finished',COUNTRIES[fold],flush=True)

if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(train,range(4)))
