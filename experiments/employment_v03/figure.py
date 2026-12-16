"""Rebuild the figure from paired outcomes. Requires matplotlib."""
import numpy as np
import matplotlib.pyplot as plt
from summarize import load, interval, HERE
from matplotlib.ticker import FormatStrFormatter

ink,teal,slate,light = '#152E40','#006B63','#496682','#E6ECEE'
plt.rcParams.update({'text.color':ink,'font.size':10,'axes.labelcolor':ink,
                     'xtick.color':ink,'ytick.color':ink,'axes.edgecolor':light})
fig, (a,b) = plt.subplots(1,2,figsize=(11,4.7))
fig.subplots_adjust(left=.095,right=.96,bottom=.28,top=.72,wspace=.31)
fig.text(.032,.917,'Continuity gain from temporary contract renewal',fontsize=18,weight='bold')
fig.text(.032,.852,'Difference in gains between training rewards  /  All jobs minus permanent jobs  /  Percentage points',fontsize=11)
boot = np.random.default_rng(42).integers(12,size=(10000,12))
for i,kind in enumerate(['Q','DQN','PPO']):
    x = load(kind)[:,:,0,0]
    change = x[:,:,2,1]-x[:,:,0,1]
    d = change[::2]-change[1::2]
    m,l,h = interval(d.mean(1),boot)
    y = 2-i
    color = teal if i==0 else slate
    a.errorbar(m,y,xerr=[[m-l],[h-m]],fmt='o',ms=7,lw=2,capsize=5,color=color)
    a.text(m,y+.21,f'{m:+.3f}',ha='center',color=color,weight='bold')
    if i == 0:
        vals = d.mean(1)
        b.bar(np.arange(12),vals,color=[teal if v>=0 else '#AD5435' for v in vals],width=.72)
a.set(yticks=[0,1,2],yticklabels=['PPO','DQN','Q'],xlim=(-.13,1.31),ylim=(-.4,2.52))
a.axvline(0,color=ink,linestyle='--',linewidth=.9,zorder=0)
a.set_title('Paired 95% bootstrap intervals',loc='left',fontsize=12,weight='bold',pad=10)
b.set(xticks=range(12),xticklabels=range(12),ylim=(-.17,.39))
b.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
b.axhline(0,color=ink,linewidth=.9)
b.set_title('Q-learning by training pair',loc='left',fontsize=12,weight='bold',pad=10)
b.set_xlabel('Training seed minus 4100')
for ax in [a,b]:
    ax.spines[['top','right','left']].set_visible(False)
    ax.grid(axis='y' if ax is b else 'x',color=light)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=6)
fig.text(.032,.105,'Primary Q-learning estimate   +0.074 pp   [−0.001, +0.152]     •     8 of 12 seed pairs above zero',weight='bold',color=teal)
fig.text(.032,.045,'Synthetic model   /   Ordinary demand, new-hire subsidy off, 50% coverage, benchmark price   /   DQN and PPO are exploratory.',fontsize=9)
fig.savefig(HERE/'continuity.png',dpi=155,facecolor='white')
