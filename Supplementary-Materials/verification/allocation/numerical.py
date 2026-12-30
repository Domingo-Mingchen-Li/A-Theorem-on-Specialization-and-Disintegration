"""Log-CES benchmark and delayed reset tests. Run in this directory.
Python 3, numpy, scipy, matplotlib. No Drive connection or data required."""
import os
for v in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[v]="1"
import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.linalg import solve
import csv
a=.35; p=1/(1-a); beta=.95; d=.08; ti=1.15; td=2.1
H=(1/beta-1+d)/a
lo=np.log1p(-d)
def share(R,t): return 1/(1+(t/R)**p) if R>t else .5
def gross(k,R,t):
    y,z=(k**a*[R,1]).T
    tr=y>t*z
    value=np.where(tr,(y+t*z)/(2*np.sqrt(t)),np.sqrt(y*z))
    first=np.where(tr,y/(2*np.sqrt(t)),value/2)
    return value,np.stack((first,value-first),axis=-1)
def parts(R):
    si,sd=share(R,ti),share(R,td)
    k=np.array([si,1-si])
    norm=H/gross(k,R,ti)[0]
    A=norm*gross(np.array([sd,1-sd]),R,td)[0]
    return k,norm,A
def optimize(R,k,T,free):
    # Aggregate-only free path, two-sector actual. Stock units are inherited total.
    _,norm,A=parts(R)
    if free:k=np.array([k.sum()])
    n=len(k)
    wt=(1-beta)*beta**np.arange(T+1);wt[-1]/=1-beta
    scale=np.sqrt(wt[:-1,None]*k).ravel()
    def objective(x,report=False):
        g=np.vstack(((x/scale).reshape(T,n),np.zeros((1,n))))
        K=k*np.exp(np.cumsum(g,0)-g)
        if free:
            gross_parts=A*K**a
            F=gross_parts[:,0]
        else:
            F,gross_parts=gross(K,R,td); F*=norm; gross_parts*=norm
        v=np.expm1(g)
        cost=K*(v+d+v*v)
        c=F-cost.sum(1)
        if c.min()<=0:
            if report:raise ValueError("infeasible")
            return 1e9,np.zeros_like(x)
        W=(wt/c)[:,None]
        L=W*(a*gross_parts-cost)
        grad=np.cumsum(L[::-1],0)[::-1]-L-W*K*np.exp(g)*(1+2*v)
        if report:
            fk=(a*gross_parts/K+2*(v+d)*v-v*v)/c[:,None]
            fi=-(1+2*v)/c[:,None]
            return K,c,fk,fi,K*(v+d),g
        return -wt@np.log(c),-grad[:-1].ravel()/scale
    x0=np.zeros(T*n)
    if T>=160:
        # Warm start the long horizon with the shorter solution, then replace.
        t=T-96
        short=optimize(R,k,t,free)[0]
        x0[:t*n]=np.diff(np.log(short),axis=0).ravel()*scale[:t*n]
    res=minimize(objective,x0,jac=True,method='L-BFGS-B',
        bounds=list(zip(lo*scale,.45*scale)),options={'ftol':1e-15,'gtol':2e-12,'maxiter':1500,'maxcor':18,'maxls':70})
    x=res.x
    # Newton refinement of free coordinates. Inactive bounds are checked afterwards.
    for iteration in range(7):
        val,grad=objective(x)
        active=(x<=lo*scale+1e-13)&(grad>=0)
        if abs(grad[~active]).max()<3e-13:break
        K,c,fk,fi,I,g=objective(x,True)
        # Centered differences for the Newton system only.
        ids=np.where(~active)[0]
        Jac=np.empty((len(ids),len(ids)))
        for col,j in enumerate(ids):
            inc=scale[j]*2.e-6
            y=x.copy();y[j]+=inc;u=objective(y)[1][ids]
            y[j]-=2*inc
            Jac[:,col]=(u-objective(y)[1][ids])/(2*inc)
        step=solve(Jac,grad[ids])
        nx=x.copy();nx[ids]-=step;nx=np.maximum(nx,lo*scale)
        if objective(nx)[0]>val+1e-13:break
        x=nx
    K,c,fk,fi,I,g=objective(x,True)
    assert g.min()>=lo-1e-12 and g.max()<.45-1e-6,(R,T,free,g.min(),g.max())
    # Upper bound on infinite-horizon utility improvement from any feasible deviation.
    # The discounted marginal value of one unit of investment includes future stocks.
    Q=np.zeros_like(fk);r=beta*(1-d);Q[-1]=fk[-1]/(1-r)
    Q[:-1]=lfilter([1],[1,-r],fk[-2::-1],axis=0,zi=r*Q[-1:])[0][::-1]
    slope=fi+beta*np.vstack((Q[1:],Q[-1:]))
    M=A*max(1,(A/d)**p)**a
    gap=M*np.maximum(slope.max(1),0)-(slope*I).sum(1)
    gap=np.maximum(gap,0)
    grad=objective(x)[1]
    pg=np.where((x<=lo*scale+1e-13)&(grad>0),0,grad)
    assert abs(pg).max()<1e-8,(R,T,free,abs(pg).max())
    return K,c,gap,abs(pg).max(),res.success
def value(x):
    return beta**(len(x)-1)*x[-1]+(1-beta)*np.dot(beta**np.arange(len(x)-1),x[:-1])
def point(R,T):
    k,norm,A=parts(R)
    K,c,g,grad,ok=optimize(R,k,T,False)
    row=dict(R=R,T=T,s_I=k[0],s_D=share(R,td),G=A-norm*gross(k,R,td)[0],grad=grad,ok=int(ok))
    for h in [0,1,5,10]:
        _,cf,gf,g2,ok2=optimize(R,K[h],T-h,True)
        row['grad']=max(row['grad'],g2);row['ok']*=int(ok2)
        dv=value(np.log(cf))-value(np.log(c[h:]))
        row['loss'+str(h)]=100*np.expm1(dv)
        row['err'+str(h)]=100*np.exp(dv)*np.expm1(max(value(g[h:]),value(gf)))
    return row
if __name__=='__main__':
    import sys
    if len(sys.argv)>1:
        for x in [1,1.16,1.5,2.1,5.,50.]:print(point(x,96))
    else:
        grid=np.unique(np.r_[1,ti,1.16,1.18,np.linspace(1.2,3,46),np.linspace(3.2,6,15),np.geomspace(6,100,16),2.087,2.1,8,20,50])
        for T in [96,192]:
            results=[]
            for R in grid:
                results.append(point(R,T))
            with open(f'delay{T}.csv','w',newline='') as out:
                w=csv.DictWriter(out,results[0]);w.writeheader();w.writerows(results)
            print(T,len(results),'worst log gradient',max(r['grad'] for r in results),'flags',sum(1-r['ok'] for r in results))
            for h in [0,1,5,10]:
                l='loss'+str(h);peak=max(results,key=lambda r:r[l])
                print(h,peak['R'],peak[l],max(r['err'+str(h)] for r in results))
