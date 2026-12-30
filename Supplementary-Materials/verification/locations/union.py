"""Two-good equilibrium, using world log price w. Normalize by integrated incomes."""
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit
from math import log
def L(x): return np.logaddexp(x,-x)-np.log(2)
class Union:
    def __init__(self,y,sig,I,a=.5,k=.32,beta=.95,d=log(2)):
        self.y=y=np.array(y,dtype=float)
        self.sig=np.array(sig,dtype=float)
        self.I=np.array(I,dtype=float)
        self.a=a;self.k=k;self.beta=beta;self.d=d
        self.m=m=1/(1-k);self.n=n=m/(1-a);self.x=2*y/n
        self.p=expit(2*y);self.hh=self.p**2+(1-self.p)**2
        self.A=self.I**(1/m)/((beta*k)**k*2**(1/n-1)*np.exp(self.x/2+L(y)/n))
        assert abs(self.sig@(self.I*np.tanh(y)))<1e-10*sum(self.I)
        assert (self.I>0).all() and k<=.5
    def local(self,w,K,b):
        v=self.d+self.sig*w
        u=self.y-self.n*v/2
        z=np.maximum(np.maximum(0,u),b)
        V=(1-self.a)*u+self.a*z
        X=np.tanh(np.maximum(0,V))
        q=self.k*K+(-self.a*L(z)+L(np.maximum(0,V)))/self.m-L(self.y)/self.n
        return q,X,z
    def spot(self,K,b,check=False):
        def F(w):
            q,X,_=self.local(w,K,b)
            return self.sig@(self.I*np.exp(q)*X)
        w=0. if abs(F(0.))<2e-14*sum(self.I) else brentq(F,-self.d,self.d,xtol=5e-15)
        q,X,z=self.local(w,K,b)
        if check:
            s=expit(2*z);pi=(1+X)/2
            Ki=np.exp(K)*self.I*self.beta*self.k
            Y=self.A*np.exp(self.x)*(Ki*pi)**self.k*s**(self.a/self.m)
            Z=self.A*(Ki*(1-pi))**self.k*(1-s)**(self.a/self.m)
            v=np.minimum(self.d+self.sig*w,self.x+2*self.a*z/self.m)
            E=Y+np.exp(v)*Z
            assert max(abs(np.log(E/(2*np.exp(v/2)*self.I))-q))<1e-9
            assert max(abs(2*Y/E-1-X))<1e-9
            assert abs(F(w))<1e-11*sum(self.I)
            # Physical exports in world units, including the melted share.
            for orientation in [1,-1]:
                out=self.sig==orientation
                ex=Y[out]-E[out]/2
                im=E[~out]/2*np.exp(-v[~out])-Z[~out]
                assert abs(ex.sum()-np.exp(self.d)*im.sum())<2e-9*(1+Y.sum()+Z.sum())
        return q,w,X,z
    def run(self,T=60,check=False,schedule=(1.,)):
        rows=[];n=len(self.y)
        for release in [-1,*range(n),n]:
            K=np.zeros(n);path=[]
            for t in range(T):
                b=np.full(n,schedule[t],float) if t<len(schedule) else np.zeros(n)
                if release==n:b[:]=0
                elif release>=0:b[release]=0
                floor=b*self.p
                zmin=.5*(np.log(np.maximum(floor,1e-50))-np.log1p(-floor))
                q,w,X,z=self.spot(K,zmin,check)
                path.append(np.array([q,np.full(n,w),X,z]))
                K=q
            rows.append(path)
        self.paths=np.array(rows)
        self.gap=self.paths[1:,:,0]-self.paths[0,:,0]
        self.welfare=(1-self.beta)*(self.beta**np.arange(T)@self.gap)
        self.own=np.diag(self.welfare)
        self.ce=np.expm1(self.own)*100
        self.W0=self.paths[:,0,1,0]
        return self
    def band(self):
        # Normalized effect (1-beta*k)/(1-beta) times log CE. One locked period.
        g=np.diag(self.gap[:-1,0])
        V=np.ptp(self.gap[:-1,0],axis=1)
        r=self.k*self.beta
        err=np.tanh(self.y)/2*r/(1-2*r)*V
        return np.array([g-err,g+err]).T
def triple(ys,r=1.,sig=(1,1,-1),**kw):
    x=np.tanh(ys)
    I=np.array([r,1.,-np.dot(np.array(sig[:2])*[r,1],x[:2])/(sig[2]*x[2])])
    return Union(ys,sig,I,**kw)
if __name__=='__main__':
    for ys in [[.15,.7,3],[.15,1.4,4],[.1,.95,2.5],[.15,1.,3.5],[.15,1.5,2],[.05,.2,.4]]:
        u=triple(ys).run(45,True)
        print(ys,'S',u.p,'I',u.I,'CE',u.ce,'w',u.W0)
        print((u.band()*100*(1-u.beta)/(1-u.beta*u.k)).round(4))
