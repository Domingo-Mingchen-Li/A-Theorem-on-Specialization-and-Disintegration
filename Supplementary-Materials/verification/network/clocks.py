"""Time to a permanent floor, new SS vs prewar production. T is a numerical horizon."""
from open_ge import *
import csv
P=Params()
def last(d,eps):
    ix=np.flatnonzero(d < -eps)
    return int(ix[-1]+1) if len(ix) else 0
def row(R,T):
    I,D,A,B=run(P,R,T=T,hist=True)
    v=A['V'][:,0]; y=A['Q'][:,0]; vd=A['Vss'][0]
    pre=I['Q'][0]; yd=D['Q'][0]
    assert max(abs(v[-1]-vd),abs(y[-1]-yd))<1e-9
    assert D['S'][0]>0
    back=last(v-pre,-log(.95)) if vd-pre>log(.95) else -1
    result=dict(R=R,S=I['S'][0],CE=100*expm1((1-P.beta[0])*(P.beta[0]**np.arange(T)@(B['Q'][:,0]-y))),
       V0=100*exp(v[0]-pre),V1=100*exp(v[1]-pre),VD=100*exp(vd-pre),pre95=back,
       worstV=100*max(0.,vd-min(v)),worstQ=100*max(0.,yd-min(y)),
       absV=last(-abs(v-vd),.001),absQ=last(-abs(y-yd),.001))
    for eps in [.0005,.001,.002,.005,.01]:
        for tag,z in [('V',v-vd),('Q',y-yd)]:
            result[tag+str(round(eps*10000))]=last(z,eps)
    return result
if __name__=='__main__':
    grid=np.unique(np.r_[np.linspace(1,4,301),5,8,12,20,40,60,100])
    rows=[row(r,100) for r in grid]
    for i,r in enumerate(rows):
        if i%8==0 or r['R'] in [2.1,4,100]:
            t=row(r['R'],180)
            assert max(abs(t[k]-r[k]) for k in t)<1e-9
    for key in ['CE','V5','V10','V20','V50','V100','Q5','Q10','Q20','Q50','Q100','worstV','worstQ','absV','absQ']:
        top=max(r[key] for r in rows); ix=[r['R'] for r in rows if r[key]==top]
        print(key,top,ix[:1],ix[-1:],len(ix))
    for r in rows:
        if r['R'] in (1.15,1.5,1.8,1.94,2.1,2.7,4,100):
            print(*(round(r[k],5) for k in ['R','CE','V0','V1','VD','V10','Q10','absV','absQ','pre95']))
    with open('clocks.csv','w',newline='') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
