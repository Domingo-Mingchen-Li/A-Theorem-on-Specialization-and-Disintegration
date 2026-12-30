import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.edgecolor':'#000000','xtick.color':'#000000','ytick.color':'#000000','text.color':'#000000','axes.labelcolor':'#000000','pdf.fonttype':42})
z=np.genfromtxt('delay192.csv',delimiter=',',names=True)
b=np.genfromtxt('delay96.csv',delimiter=',',names=True)
assert (z['ok']==1).all() and (b['ok']==1).all()
fig,ax=plt.subplots(1,2,figsize=(10.6,3.9))
fig.subplots_adjust(left=.074,bottom=.18,right=.986,top=.75,wspace=.27)
for t,title in zip(ax,['A     Remaining welfare loss','B     Tail after rescaling']):
    t.set_title(title,loc='left',size=12,fontweight='bold',pad=14,color='#000000')
    t.grid(axis='y',color='black',alpha=.11,lw=.6)
    t.tick_params(length=0,pad=5)
    t.set_axisbelow(True)
for h,color,ls in zip([0,1,5,10],['#000000','#3E6253','#000000','#3E6253'],['-','--','-.',':']):
    R=z['R'];y=z['loss'+str(h)]
    assert abs(y-b['loss'+str(h)]).max()<1e-8 and z['err'+str(h)].max()<1e-8
    t=z['s_I']*100
    ax[0].plot(t,y,color=color,label='Reset at '+str(h),ls=ls,lw=2.35)
    i=np.argmax(y)
    ax[0].scatter(t[i],y[i],color=color,s=21,zorder=3)
    sel=R>=2.1
    ax[1].plot(R[sel],y[sel]/(1-t[sel]/100),color=color,ls=ls,lw=2.35)
ax[0].set(xlim=(50,100),ylim=(0,.8),xlabel='Inherited share in the advantaged sector')
ax[0].yaxis.set_major_formatter(PercentFormatter(100,decimals=1))
ax[0].xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
ax[1].set_xscale('log')
ax[1].set(xlim=(2.1,100),ylim=(0,6),xlabel='Relative productivity R  (log scale)')
ax[1].set_xticks([2.1,5,10,20,50,100],['2.1','5','10','20','50','100'])
ax[1].minorticks_off()
ax[1].yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
fig.legend(*ax[0].get_legend_handles_labels(),loc='upper center',ncol=4,frameon=False,handlelength=3,bbox_to_anchor=(.5,1.002))
for ext in ['pdf','png']:fig.savefig('Persistence.'+ext,dpi=190)
