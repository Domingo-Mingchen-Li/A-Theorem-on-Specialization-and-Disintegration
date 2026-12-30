from results import *
from matplotlib import pyplot as plt
def get(r,b,T=32):
    u=case(r).run(T,False,schedule=b**np.arange(T))
    assert b**T*.9<.5
    beta=u.beta;rho=beta*u.k
    g=u.gap[:-1,-1]
    add=(1-beta)*beta**(T-1)/(1-rho)
    center=u.own+add*rho*np.diag(g)
    err=add*rho*np.tanh(u.y)*np.ptp(g,axis=1)/(2*(1-2*rho))
    return np.expm1(center)*100,np.max(err)
if __name__=='__main__':
    fig,axs=plt.subplots(1,2,figsize=(9.2,3.3),layout='constrained')
    rows=[]
    for ax,b,title in zip(axs,[0.,.95],['A   One period locked','B   Gradual release (95% survival)']):
        data=[]
        for r in np.arange(1,80)/20:
            ce,err=get(r,b)
            rows.append([b,r,*ce,err]);data.append([r,*ce])
        data=np.array(data)
        print('survival',b,'M-H crossings (lower grid point)',data[:-1,0][np.diff(np.sign(data[:,2]-data[:,3]))!=0])
        for i,label,c,ls in zip([1,2,3],['55%','70%','90%'],['#000000','#3E6253','#000000'],[':', '-', '--']):
            ax.plot(data[:,0],data[:,i],ls=ls,label=label,color=c,lw=2.3)
        for v in [.1,2.5]:ax.axvline(v,ls=':',lw=.9,color='#000000')
        ax.set_xlim(0,4);ax.set_ylim(bottom=0)
        ax.set_title(title,loc='left',fontsize=11,weight='bold',color='#3E6253')
        ax.set_xlabel('Prewar income ratio L / M')
        ax.set_ylabel('Welfare gain from release (%)')
        ax.grid(axis='y',color='black',alpha=.14)
        ax.spines[['right','top']].set_visible(False)
    axs[0].legend(ncol=3,loc='lower center',bbox_to_anchor=(1.1,1.1),frameon=False)
    fig.savefig('Reversal.png',dpi=210)
    np.savetxt('size.csv',rows,delimiter=',',header='survival,r,CE_L,CE_M,CE_H,tail_log_bound',comments='')
    print('largest tail error bound before floating-point rounding',np.max(np.array(rows)[:,-1]))
    for row in rows:
        if row[1] in [.1,2.5]:print(row)
