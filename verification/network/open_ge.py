"""Two competitive locations with independent savings. No calibration data.
All prices and stocks except shares are carried in natural logs internally.
Columns of the output arrays: time, then H/F. The public driver is test_ge.py.
"""
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit
from dataclasses import dataclass
from math import log, exp, tanh, cosh, sqrt, log1p, expm1
@dataclass
class Params:
    a:float=.45
    k:float=.32
    A:tuple=(1.,1.2)
    beta:tuple=(.95,.92)
    ti:float=1.15
    td:float=2.1
    survival:tuple=(.94,.9)
    def __post_init__(self):
        self.m=1/(1-self.k);self.n=self.m/(1-self.a)
        self.b=self.a/self.m
        self.lA=np.log(self.A);self.lbeta=np.log(self.beta)
        self.sav=np.log(self.k)+self.lbeta
        assert 0<self.a<1 and 0<self.k<1 and self.td>self.ti>=1
        assert all(0<=u<1 for u in self.survival)
def steady(P,x,cost):
    gap=max(0,x-log(cost))
    def Q(i,z):
        return P.m*(P.lA[i]+P.k*P.sav[i]+.5*x+(1/P.n-1)*log(2)+log(cosh(P.n*z/2))/P.n)
    if gap<1e-14:z0=0.
    else:
        def bal(z):
            return exp(Q(0,z))*tanh(P.n*z/2)-exp(Q(1,2*gap-z))*tanh(P.n*(2*gap-z)/2)
        z0=brentq(bal,0.,2*gap,xtol=1e-15)
    z=np.array([z0,2*gap-z0]);qs=np.array([Q(i,z[i]) for i in range(2)])
    return dict(S=expit(P.n*z),prices=x-z,stocks=qs+P.sav,Q=qs,z=z)
def plant(P,x,pr,lo,hi):
    s=max(lo,min(hi,1/(1+exp(-P.n*(x-pr)))))
    if s>=1: return 1.,1.,exp(x),0.
    rev=1/(1+exp(-P.m*(x-pr)-P.a*log(s/(1-s))))
    # domestic physical output per unit of local productivity and aggregate equipment
    y=exp(x)*rev**P.k*s**P.b
    z=(1-rev)**P.k*(1-s)**P.b
    return s,rev,y,z
def markets(P,x,K,L,U):
    local=np.maximum(L,.5)
    aut=x+P.b*np.log(local/(1-local))
    tau=log(P.td)
    def volume(w):
        _,_,Y,Z=plant(P,x,tau+w,L[0],U[0])
        _,_,F,G=plant(P,x,tau-w,L[1],U[1])
        return exp(P.lA[0]+P.k*K[0])*(Y-exp(tau+w)*Z)-exp(w+P.lA[1]+P.k*K[1])*(F-exp(tau-w)*G)
    if sum(aut)<=2*tau+2e-14:
        pr=aut
    else:
        l=tau-aut[1];r=aut[0]-tau
        if volume(l)<=0:w=l
        elif volume(r)>=0:w=r
        else:w=brentq(volume,l,r,xtol=1e-14)
        pr=tau+np.array([w,-w])
    data=np.array([plant(P,x,pr[i],L[i],U[i]) for i in range(2)])
    s,rev,y,z=data.T
    Y=P.lA+P.k*K+np.log(y);Z=P.lA+P.k*K+np.log(z)
    Q=np.logaddexp(Y,pr+Z)-.5*pr-log(2)
    X=2*rev-1
    err=np.exp(Q-Q.max())*X
    assert abs(err[0]-err[1])<2e-9 and X.min()>-2e-9,(x,pr,X,err)
    assert abs(rev-np.exp(Y-.5*pr-Q)/2).max()<1e-10
    return np.array([Q,pr,s,rev,Y,Z,K])
def run(P,R,T=70,delay=0,hist=False):
    x=log(R)
    I=steady(P,x,P.ti); D=steady(P,x,P.td)
    pair=[]
    for release in (False,True):
        K=I['stocks'];rows=[]
        for t in range(T):
            lock=np.power(P.survival,t)
            if release and t>=delay: lock[0]=0
            row=markets(P,x,K,lock*I['S'],1-lock*(1-I['S']))
            K=P.sav+row[0];rows.append(row)
        Q,pr,s,rev,Y,Z,K=np.stack(rows,axis=1)
        V=np.logaddexp(Y,I['prices']+Z)-.5*I['prices']-log(2)
        Vss=np.logaddexp(D['Q']+.5*D['prices']+np.log(D['S']),I['prices']+D['Q']-.5*D['prices']+np.log(1-D['S']))-.5*I['prices']
        VD=np.logaddexp(Y,D['prices']+Z)-.5*D['prices']-log(2)
        pair.append(dict(Q=Q,price=pr,s=s,rev=rev,Y=Y,Z=Z,K=K,V=V,VD=VD,Vss=Vss))
    A,B=pair
    if hist: return I,D,A,B
    b=np.array(P.beta)
    w=(1-b)*b**np.arange(T)[:,None]
    gain=((B['Q']-A['Q'])*w).sum(axis=0)
    def pv(r):return w[:,0]@r[:,0]
    result=dict(R=R,S=I['S'][0],SS=D['S'][0],z=I['z'][0],ce_H=100*expm1(gain[0]),ce_F=100*expm1(gain[1]),
      logQ_gap=100*gain[0],logV_gap=100*pv(B['V']-A['V']),logVD_gap=100*pv(B['VD']-A['VD']),
      Q0=100*(B['Q'][0,0]-A['Q'][0,0]),V0=100*(B['V'][0,0]-A['V'][0,0]),
      income_level=100*pv(np.exp(B['Q']-I['Q'])-np.exp(A['Q']-I['Q'])),
      GDP_level=100*pv(np.exp(B['V']-I['Q'])-np.exp(A['V']-I['Q'])),
      Q_ss_short=100*pv(np.maximum(D['Q']-A['Q'],0)),
      V_ss_short=100*pv(np.maximum(A['Vss']-A['V'],0)),
      VD_ss_short=100*pv(np.maximum(D['Q']-A['VD'],0)),
      Q_relative_ss=100*expm1(A['Q'][0,0]-D['Q'][0]),
      V_relative_ss=100*expm1(A['V'][0,0]-A['Vss'][0]),
      Q_long=100*expm1(D['Q'][0]-I['Q'][0]),V_long=100*expm1(A['Vss'][0]-I['Q'][0]),
      GDP_1913=100*exp(A['V'][0,0]-I['Q'][0]),Q_1913=100*exp(A['Q'][0,0]-I['Q'][0]),
      end=max(abs(y['Q'][-1]-D['Q']).max() for y in pair))
    for h in [1,5,10]:
        weights=w[:-h,0]
        for name in ['V','Q']:
            result[name+str(h)+'plus']=100*weights@(B[name][h:,0]-A[name][h:,0])
    return result
if __name__=='__main__':
    for P in [Params(),Params(a=.35,k=.1),Params(a=.65,k=.35)]:
        for R in [1,1.151,1.4,2.1,4,12,300]:
            r=run(P,R)
            print(R,*[round(r[j],8) for j in ['ce_H','ce_F','V0','logV_gap','Q_ss_short','V_ss_short','VD_ss_short','V_long','end']])
