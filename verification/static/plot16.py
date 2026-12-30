import numpy as np
from scipy.special import expit
from matplotlib import pyplot as plt
from check16 import paths,regime
k=.32;a=.45;d=np.log(2.1/1.15);n=1/((1-k)*(1-a))
_,t=regime(k,a,d)
x=np.unique(np.r_[np.linspace(0,4,2001),d,t])
s=100*expit(n*x)
D,B,A,E,V=paths(x,k,a,d)[:5]
fig,axes=plt.subplots(1,2,figsize=(10,3.9),layout='constrained')
def axis(ax,title,unit):
    ax.set_xlim(50,100);ax.set_ylim(bottom=0);ax.set_xticks([50,60,70,80,90,100])
    ax.set_xlabel('Initial leading-sector share (%)')
    ax.axvline(100*expit(n*d),color='#000000',lw=1,ls=':')
    ax.tick_params(labelsize=9)
    ax.set_title(title,loc='left',fontsize=12,color='#3E6253',weight='bold',pad=10)
    ax.set_ylabel(unit,fontsize=10)
    ax.grid(axis='y',color='black',alpha=.17)
    ax.spines[['top','right']].set_visible(False)
    ax.legend(loc='upper left',frameon=False,fontsize=9)
ax=axes[0]
for y,c,l in [(B,'#000000','Capital and real income loss'),(D,'#3E6253','Labor reallocated'),(V,'#000000','Fixed-price output loss')]:
    ax.plot(s,y*100,color=c,lw=2.35,label=l,ls=("-" if len(ax.lines)==0 else "--" if len(ax.lines)==1 else "-."))
ax.set_ylim(0,49)
axis(ax,'A   Scale and composition','Percent of respective initial totals')
ax=axes[1]
for y,c,l in [(A,'#000000','Gross movement (L1)'),(E,'#3E6253','Euclidean distance'),(B,'#000000','Net contraction')]:
    ax.plot(s,y*100,color=c,lw=2.35,label=l,ls=("-" if len(ax.lines)==0 else "--" if len(ax.lines)==1 else "-."))
ax.set_ylim(0,78)
axis(ax,'B   Sectoral capital stocks','Percent of initial capital')
fig.savefig('ScaleComposition.png',dpi=220)
