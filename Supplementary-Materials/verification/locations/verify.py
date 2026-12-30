"""Independent exact rational proof of two impact rankings.
Only fractions and integers. Stored brackets need opposite signs, not a solver.
"""
if not __debug__: raise RuntimeError("Run with assertions enabled")
from fractions import Fraction as F
class J:
    D=10**22
    def __init__(self,l,h=None):
        if h is None:h=l
        l=F(l);h=F(h)
        assert l<=h
        self.l=F(l*self.D//1,self.D)
        self.h=F(-((-h*self.D)//1),self.D)
    def __neg__(s):return J(-s.h,-s.l)
    def __add__(s,t):
        t=j(t);return J(s.l+t.l,s.h+t.h)
    __radd__=__add__
    def __sub__(s,t):return s+-j(t)
    def __rsub__(s,t):return j(t)+-s
    def __mul__(s,t):
        t=j(t);r=[a*b for a in [s.l,s.h] for b in [t.l,t.h]]
        return J(min(r),max(r))
    __rmul__=__mul__
    def __truediv__(s,t):
        t=j(t);assert t.l>0
        return s*J(1/t.h,1/t.l)
    def pos(s):return J(max(s.l,0),max(s.h,0))
def j(x):return x if isinstance(x,J) else J(x)
def log(x):
    t=(j(x)-1)/(j(x)+1)
    assert t.l>=-F(4,5) and t.h<=F(4,5)
    p=t*t
    v=J(0)
    for k in range(100,-1,-1):v=F(2,2*k+1)+p*v
    e=2*F(4,5)**203/(203*(1-F(4,5)**2))
    return v*t+J(-e,e)
def exp(x):
    assert x.l>=-3 and x.h<=3
    v=J(1);e=F(27)
    for i in range(48,0,-1):
        v=1+x*v/i
        e*=F(3,i)
    return v+J(-e,e)
def L(x):return log((exp(x)+exp(-x))/2)
T=[F(1,10),F(2,5),F(4,5)]
y=[log((1+t)/(1-t))/2 for t in T]
d=log(F(13,10));a=F(1,2);m=F(25,17);beta=F(19,20);rho=beta*F(8,25)
def spot(r,w,release):
    val=J(0);q=[]
    for i,(I,s) in enumerate(zip([r,1,(4-r)/8],[-1,1,-1])):
        u=y[i]-m*(d+s*w)
        z=u.pos() if release==i else y[i]
        t=((u+z)/2).pos()
        qi=(L(t)-(L(z)+L(y[i]))/2)/m
        X=(exp(t)-exp(-t))/(exp(t)+exp(-t))
        val+=s*I*exp(qi)*X
        q.append(qi)
    return val,q
def check(r,roots,order):
    Q=[]
    for release,k in enumerate(roots,-1):
        w=J(F(k-2,10**8),F(k+2,10**8))
        assert spot(r,J(w.l),release)[0].l>0
        assert spot(r,J(w.h),release)[0].h<0
        Q.append(spot(r,w,release)[1])
    ranges=[]
    for i in range(3):
        gap=[b-a for a,b in zip(Q[0],Q[i+1])]
        span=max(v.h for v in gap)-min(v.l for v in gap)
        E=rho*T[i]*span/(2*(1-2*rho))
        band=100*(1-beta)/(1-rho)*(gap[i]+J(-E,E))
        ranges.append((band.l*10000//1,-((-band.h*10000)//1)))
    assert ranges[order[0]][0]>0 and all(ranges[l][1]<ranges[h][0] for l,h in zip(order,order[1:]))
    return ranges
if __name__=='__main__':
    print('Outward ranges, 100 log CE in 1/10000 units')
    print('r=0.1',check(F(1,10),[-10351211,-10351211,-16757410,-4551004],[0,1,2]))
    print('r=2.5',check(F(5,2),[11960547,11960547,-5587694,12697470],[0,2,1]))
