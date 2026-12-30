"""Direct equilibrium at high comparative advantage for Section 7.
Prices use domestic leaders and are normalized by geometric mean one.
Checks every assumed trade direction and zero profit on active routes.
"""
import numpy as np
from scipy.optimize import root
from scipy.special import softmax, logsumexp
N=3
m=2.;n=4.;k=a=.5;beta=.95
A=np.array([1.,1.,100.])
# rows are destinations, columns are goods
tau=np.array([[1,1.01,8],[1.01,1,1.01],[1.01,1.01,1.]])
def prices(v):
    return np.r_[v,-np.sum(v)]
def clear(f,guess):
    def fun(v):
        lE,pi=f(prices(v))[:2]
        return (softmax(lE)@pi-1/N)[:-1]
    res=root(fun,guess[:2],tol=1e-11)
    if np.max(abs(fun(res.x)))>2e-12:raise ValueError(res)
    return prices(res.x)
def alloc(z,base):
    # solve each constrained assignment by eliminating binding coordinates
    s=np.zeros((N,N))
    for i in range(N):
        if abs(1-base[i].sum())<1e-13:
            s[i]=base[i]
            continue
        free=np.ones(N,bool)
        for j in range(N):
            s[i,free]=(1-s[i,~free].sum())*softmax(n*z[i,free])
            bind=free & (s[i]<base[i])
            if not bind.any():break
            s[i,bind]=base[i,bind];free[bind]=False
    return s
def test(R,T=60):
    prod=np.log(R)*np.eye(N)+np.log(A)[:,None]
    def pre(v):
        lE=m*(logsumexp(n*(prod+v),axis=1)/n+k*np.log(beta*k/N))
        return lE,softmax(n*(prod+v),axis=1)
    v=clear(pre,np.log(A).mean()-np.log(A))
    E,S=pre(v)
    K0=E+np.log(beta*k/N)
    output=[];worst=0;minimum=1
    for experiment in range(2):
        K=K0.copy();trajectory=[];price=v.copy()
        for t in range(T):
            floor=S*(1. if t==0 else .9 if t==1 else 0.)
            if experiment:floor[0]=0.
            def post(w):
                z=prod+np.log(tau)+w
                s=alloc(z,floor)
                lRev=m*z+a*np.log(s)
                lE=k*K+logsumexp(lRev,axis=1)/m
                return lE,softmax(lRev,axis=1),s
            price=clear(post,price)
            lE,pi,s=post(price)
            # Independently calculate quantities, shipments, budget residuals.
            local_p=np.exp(price)*tau
            y=np.exp(prod)*((np.exp(K)[:,None]*pi)**k)*s**(a/m)
            cons=np.exp(lE)[:,None]/(N*local_p)
            net=(cons-y)*local_p/np.exp(lE)[:,None]
            minimum=min(minimum,net[~np.eye(N,dtype=bool)].min())
            resid=np.max(abs((cons*tau).sum(0)-(y*tau).sum(0))/np.diag(y))
            # own production consumed locally first, local weak output offsets imports
            budget=np.max(abs(net.sum(1)))
            worst=max(worst,resid,budget)
            assert minimum>0 and worst<1e-10 and (s>=floor-1e-12).all()
            Q=lE-np.log(N)-np.log(local_p).mean(1)
            trajectory.append(Q)
            K=np.log(beta*k)+Q
        output.append(trajectory)
    change=np.array(output[1])-np.array(output[0])
    loggain=(1-beta)*(beta**np.arange(T)@change)
    return [R,T,*loggain,loggain[0]*R**n,change[0,0]*R**n,change[1,0]*R**n,minimum,worst]
if __name__=='__main__':
    # Retain the first counterexample and check a second, better-conditioned case.
    rows=[]
    for R in [10.,20.,30.,50.,80.,100.]:
        for T in [40,80]:
            val=test(R,T);rows.append(val)
            print(R,T,'home log gain and scaled coefficient, min net import, residual',val[2],val[5],val[-2:])
    target=.05*(-.163063991460748+4662e-8)
    print('Analytic limit',target)
    assert rows[-1][2]<0
    print("Original example: slow convergence at R=100. Now change A3 to 5 and tau31 to 2.")
    A[2]=5;tau[0,2]=2
    newrows=[]
    for R in [5.,10.,20.,30.,50.]:
        for T in [40,80]:
            val=test(R,T);newrows.append(val)
            print(R,T,val[2],val[5],val[-1])
    target2=-.003017997018912596
    assert abs(newrows[-1][5]-target2)<1e-5
    np.savetxt('reversal2.csv',newrows,delimiter=',',comments='',header='R,T,loggain_H,loggain_2,loggain_3,scaled,scaled0,scaled1,min_net_import,max_residual')
    np.savetxt('reversal.csv',rows,delimiter=',',comments='',header='R,T,loggain_H,loggain_2,loggain_3,scaled,scaled0,scaled1,min_net_import,max_residual')
