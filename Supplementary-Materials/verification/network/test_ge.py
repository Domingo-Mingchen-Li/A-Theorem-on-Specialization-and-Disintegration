from open_ge import Params,run,steady,markets
import numpy as np
import csv
from math import log,exp,cosh,expm1
def tail(P):
    d=P.td/P.ti
    w=log(P.A[0]/P.A[1])+P.k*log(P.beta[0]/P.beta[1])
    u=(P.ti*exp(w))**P.n
    C=u/P.m*((1-P.a)*d**P.n-d**P.m+P.a)
    E=2*u*(d**P.n-d**P.m)
    return np.array([(1-b)*((1-2*i)*E+C/(1-b*P.k))/2 for i,b in enumerate(P.beta)])
def check(P):
    for x in np.linspace(0,3,27):
        for tau in (P.ti,P.td):
            from dataclasses import replace
            pp=replace(P,ti=1.,td=tau) if tau>1 else P
            if tau==1:continue
            ss=steady(P,x,tau)
            Q,r,s,rev,Y,Z,K=markets(pp,x,ss['stocks'],np.zeros(2),np.ones(2))
            assert max(abs(ss['Q']-Q))<1e-10 and max(abs(ss['S']-s))<1e-10
    P0=run(P,P.ti*1.01,T=110)
    z=P0['z'];g=P.b*log(cosh(P.n*z/2))
    gv=g+log(cosh(z/2))-log(cosh((1+P.b*P.n)*z/2))
    assert abs(P0['V0']/100-gv)<1e-11
    assert abs(P0['logQ_gap']/100-g*(1-P.beta[0])/(1-P.beta[0]*P.k))<1e-11
    assert abs(P0['Q_relative_ss']/100-expm1((P.k-P.a)*log(cosh(P.n*z/2))))<1e-11
    print('tail H,F',tail(P))
    for R in [30.,100.,300.]:
        t=run(P,R,95);est=np.log1p(np.array([t['ce_H'],t['ce_F']])/100)*R**P.n
        print(' R',R,est,'rel err',max(abs(est/tail(P)-1)))
    assert max(abs(est/tail(P)-1))<.003
def dump(name,rows):
    with open(name,'w',newline='') as out:
        w=csv.DictWriter(out,rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':
    P=Params()
    check(P)
    results=[]
    for r in np.unique(np.r_[1.,1.15,np.linspace(1.16,3.50,118),np.linspace(3.55,5,30),np.geomspace(5,60,32),1.4,2.1,4.,12.,100.]):
        results.append(run(P,r,T=90))
    dump('two_location.csv',results)
    for name in ['ce_H','ce_F','V0','logV_gap','Q_ss_short','V_ss_short','V1plus','Q1plus','end']:
        lo=min(results,key=lambda v:v[name]);hi=max(results,key=lambda v:v[name])
        print(name,'min',lo[name],'at',lo['R'],'max',hi[name],'at',hi['R'])
    print('grid',len(results))
    rng=np.random.default_rng(17)
    rows=[]
    for j in range(200):
        a=rng.uniform(.15,.75);k=rng.uniform(.1,.65)
        AH=exp(rng.uniform(-1.,1.));t=rng.uniform(1.01,1.3)
        td=t*rng.uniform(1.15,2.5);R=t*exp(rng.uniform(.01,1.8))
        beta=tuple(rng.uniform(.8,.98,2));sur=tuple(rng.uniform(.65,.96,2))
        M=Params(a,k,(AH,1.),beta,t,td,sur)
        z=run(M,R,T=110)
        B=(td/t)**M.m*max(1.,(AH*(beta[0]/beta[1])**k)**M.m)
        test=k<=.5 and beta[0]*k*B<1-beta[0]*k
        if test: assert z['ce_H']>=-1e-8
        rows.append(dict(test=int(test),a=a,k=k,AH=AH,ti=t,td=td,bH=beta[0],bF=beta[1],sH=sur[0],sF=sur[1],**z))
    dump('draws.csv',rows)
    print('Sufficient condition',sum(r['test'] for r in rows),'of',len(rows),'H losses',sum(r['ce_H']<-1e-8 for r in rows),'opposite signs',sum(r['ce_H']*r['logV_gap']<-1e-9 for r in rows))
