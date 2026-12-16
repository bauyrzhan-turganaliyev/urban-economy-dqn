import csv
import matplotlib.pyplot as plt
with open('contrasts.csv') as f:
    rows=list(csv.DictReader(f))
fig,axes=plt.subplots(1,2,figsize=(10,3.8))
for ax,key,title,col in zip(axes,['employment','retention'],['Employment, steps 1–120','Continuous employment at step 132'],['#086965','#b14c2e']):
    ax.axvline(0,color='#68778a',ls='--',lw=1)
    for i,row in enumerate(r for r in rows if r['metric']==key and r['regime']=='all'):
        m,l,h=[float(row[k]) for k in ('mean_delta','lo','hi')]
        ax.errorbar(m,2-i,xerr=[[m-l],[h-m]],fmt='o',color=col,capsize=4,lw=2)
        ax.text(m,2-i+.17,f'{m:+.2f}',ha='center',color=col)
    ax.set(yticks=[0,1,2],yticklabels=['PPO','DQN','Q'],ylim=(-.45,2.6),title=title,xlabel='Difference in percentage points')
    ax.spines[['right','top','left']].set_visible(False)
fig.suptitle('All-jobs reward minus permanent-jobs reward',weight='bold',size=15)
fig.tight_layout(rect=(0,.08,1,.97))
fig.text(.5,.02,'Synthetic pilot   /   95% paired bootstrap intervals   /   12 seed pairs   /   9 equally weighted regimes',ha='center')
fig.savefig('effects.png',dpi=180)
