"""Checks of Sections 8 and 9 using separate nonlinear equations."""
import numpy as np
from scipy.optimize import brentq,root
from scipy.special import logsumexp,softmax
k=.32;m=1/(1-k)
a=np.array([[.55,.25,.45],[.34,.56,.58],[.35,.53,.4]])
g=a/a.sum(1)[:,None];N=len(a);A=np.array([1.,1.28,.86]);beta=np.array([.95,.93,.91])
def assignment(v,x):
    u=m*(v+x*np.eye(N));s=np.empty_like(u)
    for i in range(N):
        def z(r):return g[i]*np.exp((u[i]-r)/(1-a[i]))
        L=brentq(lambda r:z(r).sum()-1,u[i].min()-1,u[i].max()+1)
        s[i]=z(L)
    rev=u+a*np.log(s/g)
    return s,softmax(rev,axis=1),logsumexp(rev,axis=1)
def entry(x):
    def residual(v,full=False):
        v=np.r_[v,-sum(v)]
        S,pi,r=assignment(v,x)
        w=softmax(m*np.log(A*(beta*k)**k)+r)
        if full:return S,pi,v
        return (w@pi)[:-1]-1/N
    res=root(residual,np.zeros(N-1),tol=1e-11)
    assert np.linalg.norm(res.fun)<1e-11
    S,pi,v=residual(res.x,True)
    U=(1-a)*np.log(S/g)
    assert abs((U[0,0]+U[1,1]-U[0,1]-U[1,0])/(2*m)-x)<1e-10
    # autarky producer prices, separately for both paths
    i=0
    def prices(s):
        y=x*np.eye(N)+a/m*np.log(s/g)
        return y.mean(1)[:,None]-y
    f=S.copy();f[0]=g[0]
    v0=prices(S); v1=prices(f)
    assert max(np.ptp(t,axis=0).max() for t in (v0,v1))<np.log(1.4)
    assert (g>.94*S).all()
    gain=(a[i]*np.log(g[i]/S[i])).sum()/(m*N)
    direct=(v1[i,0]-v0[i,0])+(a[i,0]/m)*np.log(g[i,0]/S[i,0])
    assert abs(direct-gain)<1e-12
    return [x,S[0,0],gain,gain/x**2,k*gain,k**5*gain]
def unequal(R):
    # global support and impact test on the two-exponent branch
    al=np.array([.34,.22]);nu=np.array([.32,.52]);rho=1/.95-1+.08
    gamma=nu/nu.sum();b=nu/(1-al);tau=2.1
    def eq(u,full=False):
        l=softmax(np.log(gamma)+[u,0.])
        y=np.exp(np.log([R,1])/(1-al)+b*np.log(l/gamma))
        if full:return y,l
        return u-np.log(y[0]/y[1])
    y,l=eq(brentq(eq,0 if R>1 else -1,60),True)
    K=al*y/(2*rho)
    assert abs(nu*y/l-(nu*y/l).mean()).max()<1e-9
    def dom(kk):return np.array([R,1])*(kk/(al/(2*rho)))**al
    Y=dom(K)
    F=np.sqrt(Y.prod())
    optimum=K.sum()*al/al.sum()
    Z=dom(optimum)
    assert 1/tau<Y[0]/Y[1]<tau and 1/tau<Z[0]/Z[1]<tau
    return [R,K[0]/K.sum(),(np.sqrt(Z.prod())-F)/K.sum()/np.log(R)**2]
if __name__=='__main__':
    L=np.array([entry(x) for x in [.0005,.001,.002,.005,.01,.02]])
    M=np.array([unequal(1+x) for x in [.0005,.001,.002,.005,.01,.02]])
    print(L,M,sep='\n')
    np.savetxt('network_entry.csv',L,delimiter=',',header='x,S11,g,g_per_x2,g1,g5',comments='')
    np.savetxt('capital_entry.csv',M,delimiter=',',header='R,S1,static_gain_per_logR2',comments='')
