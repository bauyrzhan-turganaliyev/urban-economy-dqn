"""Render the two figures from published CSVs."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from economy import csv, HERE, COUNTRIES, DATA

ink,teal,slate,orange,grid = '#142F42','#006A61','#526B83','#B74B1C','#DCE5EC'
plt.rcParams.update({'text.color':ink,'font.size':10,'axes.labelcolor':ink,
                     'xtick.color':ink,'ytick.color':ink,'axes.edgecolor':grid})
names = [r['name'] for r in DATA]
def rows(source):
    with (HERE/source).open() as f:
        return list(csv.DictReader(f))

def setup(ax):
    ax.spines[['left','top','right']].set_visible(False)
    ax.grid(axis='x',color=grid,linewidth=.65)
    ax.tick_params(length=0,pad=6)
    ax.set_axisbelow(True)

def flow():
    fig,ax=plt.subplots(figsize=(9.4,3.8))
    fig.subplots_adjust(left=.16,right=.963,bottom=.22,top=.75)
    for i,(r,inact) in enumerate(zip(rows('diagnostics.csv'),rows('flow_check.csv'))):
        low,high = [float(r[k]) for k in ('job12_min_pct','job12_max_pct')]
        y = 3-i
        ax.plot([low,high],[y,y],lw=6,c=teal,solid_capstyle='round',label='Simulator range' if i==0 else '')
        ax.text((low+high)/2,y+.2,f'{low:.1f}–{high:.1f}',ha='center',color=teal,weight='bold',size=9)
        if i<3:
            for j,(value,mark,clr,lab) in enumerate([(r['eurostat_job12_approx_pct'],'o',orange,'Eurostat, approx.'),
                    (inact['active_only_pct'],'D',slate,'Among those still active, approx.')]):
                ax.scatter(float(value),y,s=40,marker=mark,color=clr,zorder=3,label=lab if i==0 else '')
                ax.text(float(value),y+.2,f'{float(value):.0f}',ha='center',color=clr,weight='bold',size=9)
        else:
            ax.text(8,y,'No comparable Eurostat observation',va='center',color=slate,fontsize=9)
    ax.set(xlim=(0,92),ylim=(-.43,3.61),yticks=range(3,-1,-1),yticklabels=names,
           xlabel='Employed at follow-up (% of people initially unemployed)')
    setup(ax)
    fig.text(.028,.9,'Employment one year after unemployment',fontsize=15,weight='bold')
    ax.legend(loc='lower left',bbox_to_anchor=(-.18,1.005),frameon=False,ncol=3,fontsize=9.6)
    fig.savefig(HERE/'flows.png',dpi=180)
    plt.close(fig)

def transfer():
    fig,axes=plt.subplots(1,2,figsize=(9.4,3.95))
    fig.subplots_adjust(left=.164,right=.978,bottom=.20,top=.69,wspace=.17)
    for i,(ax,m,title) in enumerate(zip(axes,['employment','continuity'],['Average employment','12-month continuity'])):
        setup(ax)
        ax.axvline(0,color=ink,ls='--',lw=.8)
        ax.axhspan(-.42,.42,color='#E7F5F1')
        records=[r for r in rows('paired.csv') if r['case']=='common' and r['metric']==m]
        for j,r in enumerate(records):
            lo,d,hi=map(float,(r['low'],r['delta'],r['high']))
            clr=teal if j==4 else slate
            ax.errorbar(d,4-j,xerr=[[d-lo],[hi-d]],fmt='o',ms=6,lw=2,capsize=3,color=clr)
        ax.set_title(title,fontsize=11,weight='bold',pad=10)
        ax.set(ylim=(-.5,4.5),yticks=range(4,-1,-1),yticklabels=names+['Equal weight'] if not i else [],
               xlim=(-.15,.16) if i==0 else (-.041,.019),
               xticks=[-.15,-.075,0,.075,.15] if i==0 else [-.04,-.03,-.02,-.01,0,.01])
        ax.xaxis.set_major_formatter(FormatStrFormatter('%.3f' if i==0 else '%.2f'))
    fig.text(.028,.906,'What changes when the planner counts every job?',weight='bold',fontsize=15)
    fig.text(.028,.822,'All-jobs reward minus permanent-only reward. Points are mean differences in percentage points.',fontsize=10)
    fig.text(.028,.034,'Bars show paired 95% bootstrap intervals over training runs. Panel scales differ. Countries label simulations.',fontsize=9,color=slate)
    fig.savefig(HERE/'transfer.png',dpi=180)
    plt.close(fig)

if __name__ == '__main__':
    flow()
    transfer()
