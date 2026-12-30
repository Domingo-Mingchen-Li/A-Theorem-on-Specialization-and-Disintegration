"""Static supporting-price checks and limiting counterexamples."""
from numerical import *
from scipy.special import logsumexp,softmax
from scipy.optimize import LinearConstraint
def asym(x):
    n=3; w=np.array([.22,.3,.48]); gam=np.array([.5,.3,.2])
    h=w**(1/p); prod=h[:,None]*np.exp(x*np.eye(n))
    k=gam[None,:]*prod**p/(prod**p).sum(axis=0)
    wt=(w[:,None]*gam).ravel()
    def solve_prices(active,variable):
        C=[];bnd=[]
        for i in range(n):
            for l in range(n):
                if i==l: continue
                for j in range(n):
                    row=np.zeros((n,n));row[l,j]=1;row[i,j]=-1
                    C.append(row.ravel())
                    bnd.append(np.log(1.35+.04*((3*i+2*l+5*j)%8)) if active else 0.)
        def val(t):
            z=t+np.log(prod.ravel())
            if variable:
                return logsumexp(p*z)/p-t@wt, softmax(p*z)-wt
            z=z+a*np.log(k.ravel())
            return logsumexp(z)-t@wt,softmax(z)-wt
        if not active:
            # At integrated optimum each physical sector output is gamma^a times TFP index.
            t=np.tile((1-a)*np.log(gam)-np.log((prod**p).sum(0))/p,n)
            return np.exp(val(t)[0])
        res=minimize(val,np.zeros(n*n),jac=True,method='SLSQP',
                     constraints=LinearConstraint(C,-np.inf,bnd),options=dict(ftol=1e-13,maxiter=500))
        assert res.success and max(np.array(C)@res.x-bnd)<1e-8
        return np.exp(res.fun)
    AI=solve_prices(False,True);AD=solve_prices(True,True);actual=solve_prices(True,False)
    if x<=.08:
        domestic=np.exp(wt@np.log((prod*k**a).ravel()/wt))
        assert abs(actual-domestic)<2e-9
    assert AI+1e-9>=AD>=actual-1e-9
    return [x,H*AD/AI,H*actual/AI,H*(AD-actual)/AI,*np.diag(k/k.sum(1)[:,None])]
def compare():
    z=[]
    for R in np.geomspace(2.11,1e4,120):
        k,norm,A=parts(R)
        q=(ti/R)**p;r=td/ti
        G=H*np.sqrt(ti/td)*(((1+r**p*q)/(1+q))**(1/p)-(1+r*q)/(1+q))
        z.append(abs(G-(A-norm*gross(k,R,td)[0])))
    assert max(z)<2e-14
    print('Mirror gap error',max(z))
    B=4/3; r=39/40
    print('Disposal CE floor',100*((4/9)/((B-r)/2+B*B/(8*r))-1))
    print('Margin knife-edge CE floor',100*(np.sqrt(((16/3)**2+1)/2)-1))
    # Arbitrary ranks, price means in a separate-budget economy.
    gam=np.array([.21,.17,.25,.37]);slope=np.array([1,.71,.34,0])
    pi=np.array([.82,1.39,1.24,1.45])
    for x in [5,10,20,30]:
        weights=softmax(np.log(gam)+p*slope*x)
        pr=weights@pi**p
        gap=pr**(1/p)-weights@pi
        assert gap>0
        print('Hub x, price gap rescaled',x,gap*np.exp(p*.29*x))
    L=np.array([asym(v) for v in [0,.001,.002,.01,.02,.04,.08,.2,.5,1,2,4,6,8,10]])
    assert (np.diff(L[:,4:],axis=0)>0).all()
    assert abs(L[1,3]/L[2,3]-.25)<.002
    np.savetxt('network.csv',L,delimiter=',',header='x,a,b,impact_gap,s11,s22,s33',comments='')
    print('Network x, gap/x^2',L[1:4,0],L[1:4,3]/L[1:4,0]**2)
if __name__=='__main__': compare()

def check_linear_response():
    # Independent spectral solution on 90 dates versus the infinite sine kernel.
    from scipy.sparse import diags,kron,eye,csc_matrix
    from scipy.sparse.linalg import spsolve
    rng=np.random.default_rng(1918)
    n=4; T=90; b=.95; err=0.; low=1
    om=np.pi*(np.arange(2048)+.5)/2048
    v=1+1/b-2*np.cos(om)/np.sqrt(b)
    w=2*np.sin(om)**2/(b*v*len(v))
    for e in [.12,.45,1,3,15]:
        for trial in range(10):
            a=rng.dirichlet(np.ones(n))*.72; s=.43
            B=(np.diag(a)-(1-1/e)*np.outer(a,a))/(s*(1-s))
            C=np.diag(rng.uniform(.01,3,n)); C[0,0]=0
            D=(a+v[:,None]*s*(1-s)*C.diagonal())
            x=a/D
            target=(1-(1-1/e)*a.sum())*x/(1-(1-1/e)*(x@a))[:,None]
            one_minus=w@target
            tri=diags([-1/np.sqrt(b),1+1/b,-1/np.sqrt(b)],[-1,0,1],shape=(T,T))
            mat=kron(eye(T),B)+kron(tri,C)
            rhs=np.zeros(T*n);rhs[:n]=C.diagonal()/np.sqrt(b)
            # Use the finite block tridiagonal system as a separate boundary test.
            sol=spsolve(csc_matrix(mat),rhs)[:n]/np.sqrt(b)
            low=min(low,min(one_minus));err=max(err,np.max(abs(1-sol-one_minus)))
    print('90-date truncation discrepancy',err,'minimum response',low)
    assert low>0 and err<0.003
if __name__=='__main__': check_linear_response()
