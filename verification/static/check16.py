"""Formulas checked against levels at independently computed factor allocations."""
import numpy as np
from scipy.special import expit
from scipy.optimize import brentq
from scipy.integrate import quad
from check14 import L
import csv
def paths(x,k,a,d):
    m=1/(1-k);n=m/(1-a);v=np.minimum(x,d)
    si=expit(n*x);sd=expit(n*(x-v));logK=(m/n)*(L(n*x/2)-L(n*(x-v)/2))
    R=np.exp(-logK);B=1-R
    dk=np.array([si-R*sd,1-si-R*(1-sd)])
    V=logK-v/2-np.log(sd+(1-sd)*np.exp(-v))
    return si-sd,B,np.abs(dk).sum(0),np.linalg.norm(dk,axis=0),1-np.exp(-V),logK,V
def regime(k,a,d):
    m=1/(1-k);n=m/(1-a)
    C=m*(-np.expm1(-n*d));F=n*(-np.expm1(-d))
    H1=C*(1+np.exp(-d))-F*(1+np.exp(-n*d))
    if C>=F:return 'rising',np.inf
    if H1<=0:return 'cutoff',d
    return 'later',d-np.log((F-C)/(C*np.exp(-d)-F*np.exp(-n*d)))/n
def independent(x,k,a,d):
    m=1/(1-k);n=m/(1-a)
    def ss(v):
        s=expit(n*(x-v))
        # Evaluate quantities at unit K, then solve stationary saving.
        Y=np.exp(x)*s**(k+a/m);Z=(1-s)**(k+a/m)
        q=(Y+np.exp(v)*Z)/(2*np.exp(v/2))
        K=(.95*k*q)**m
        return K,K**k*(Y+Z)
    return np.log(np.array(ss(0.))/ss(min(x,d)))
def more_general():
    # g'(s)=s^(-1/2) exp(-2s). g(s) by substitution.
    from scipy.special import erf
    k=.36;m=1/(1-k)
    g=lambda s: np.sqrt(np.pi/2)*erf(np.sqrt(2*s))
    def H(s):return .5*np.log(s/(1-s))+2*(2*s-1)
    def price(u):
        s=brentq(lambda s:H(s)-m*u,1e-14,1-1e-14)
        return m*u+np.log(g(s)/g(1-s)),s
    worst=0
    for sig in [.4,1.,2.5]:
        logP=lambda v: v/2 if sig==1 else v/2+L((1-sig)*v/2)/(1-sig)
        d=.58
        def value(x):
            v=brentq(lambda v:price(x-v)[0]-(sig-1)*v,0,4) if x else 0
            v=min(v,d)
            def at(v):
                b,s=price(x-v)
                return v+np.log(np.exp(m*(x-v))*g(s)+g(1-s))/m-logP(v),expit(b)
            return m*(np.array(at(0))-at(v))
        for x in [.1,.25,.4,.8,1.,1.7,2.4]:
            e=1e-5
            lhs=(value(x+e)[0]-value(x-e)[0])/(2*e)
            worst=max(worst,abs(lhs-value(x)[1]))
    assert worst<2e-7
    print('Nonpower scale derivative max error',worst)
if __name__=='__main__':
    rows=[];worst=0
    for k in [.12,.25,.32,.46,.6]:
        for a in [.05,.2,1/3,.45,.6,.8]:
            for d in [.05,.15,.3,np.log(2.1/1.15),.95,1.6]:
                n=1/((1-k)*(1-a))
                x=np.unique(np.r_[np.linspace(0,d,401),d+np.linspace(0,12/n,1001)])
                D,B,A,E,V,M,MV=paths(x,k,a,d)
                h=np.searchsorted(x,d)
                assert min(np.diff(B))>-1e-12 and np.argmax(A)==h and np.argmax(D)==h
                assert max(np.diff(A[h:]))<1e-12
                if a>=1/3:assert max(np.diff(E[h:]))<1e-12
                mode,t=regime(k,a,d)
                assert min(np.diff(V[x<=t]),default=0)>-1e-11 and max(np.diff(V[x>=t]),default=0)<1e-11
                for i in [50,400,470,575]:
                    worst=max(worst,max(abs(independent(x[i],k,a,d)-[M[i],MV[i]])))
                area=quad(lambda z:expit(n*z)-expit(n*max(0,z-d)),0,d+40/n,points=[d])[0]
                assert abs(area-d/2)<1e-9
                rows.append([k,a,d,mode,t,E[h],E[-1],max(np.diff(E[h:]))])
    with open('grid16.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow('kappa a d volume_case peak_volume_x euclid_cutoff euclid_last largest_euclid_increment_after_cutoff'.split());w.writerows(rows)
    from collections import Counter
    print(len(rows),Counter(row[3] for row in rows),'max level discrepancy',worst)
    assert worst<1e-10
    more_general()
    k=.32;a=.45;d=np.log(2.1/1.15)
    mode,t=regime(k,a,d)
    print('benchmark',mode,'peak x',t,'raw relative productivity',1.15*np.exp(t))
    for x in [d,t,30]:
        print(x,paths(x,k,a,d)[:5])
