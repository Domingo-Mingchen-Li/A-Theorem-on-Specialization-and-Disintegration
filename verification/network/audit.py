from clocks import *
from matplotlib import pyplot as plt
data=np.genfromtxt('clocks.csv',names=True,delimiter=',')
rows=[]
for r in data:
    I,D,A,B=run(P,r['R'],100,hist=True)
    rad=max(np.max(abs(h['K'][-1]-D['stocks'])) for h in (A,B))+1e-10
    bound=P.k*(2*P.n-1)*rad
    lock=np.power(P.survival,99)
    margin=min(np.min(np.log(s/u)-2*P.n*P.k*rad) for s,u in
               [(D['S'],lock*I['S']),(1-D['S'],lock*(1-I['S']))])
    gap=A['Vss'][0]-I['Q'][0]-log(.95)
    assert margin>0 and bound<min(.0005,abs(gap))
    assert (gap<0)==(r['pre95']==-1)
    rows.append([r['R'],rad,margin,bound,abs(gap),2*P.k*rad*P.beta[0]**99])
np.savetxt('bounds.csv',rows,delimiter=',',header='R,radius,slack,volumeBound,floorMargin,logCEbound',comments='')
print(len(rows),np.min(rows,axis=0),np.max(rows,axis=0))
print('pre95 failed',sum(data['pre95']==-1), 'first',min(data['R'][data['pre95']==-1]))
d=data[data['R']<=4]
fig,ax=plt.subplots(1,2,figsize=(10,3.4),layout='constrained')
for a in ax:
    a.spines[['right','top']].set_visible(False)
    a.grid(axis='y',color='black',alpha=.2)
    a.set_xlabel('Relative productivity R')
    a.axvline(2.1,ls=':',color='#000000')
    a.set_xlim(1,4)
ax[0].plot(d['R'],d['CE'],color='#3E6253',lw=2.5)
ax[0].set_title('A    Welfare gain from release (%)',loc='left')
ax[1].set_title('B    Production at prewar prices (periods)',loc='left')
for k,c,l in [('absV','#000000','Inside band'),('V10','#000000','Above floor')]:
    ax[1].step(d['R'],d[k],where='mid',ls="-" if k=="absV" else "--",color=c,label=l,lw=2)
ax[1].legend(frameon=False)
fig.savefig('Recovery.png',dpi=220)
