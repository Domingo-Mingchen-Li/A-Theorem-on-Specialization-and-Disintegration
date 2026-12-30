"""Outward interval enclosures for the CES benchmark. Uses only Python decimal.
Run with assertions enabled. Decimal.ln and exp are correctly rounded in
round-to-nearest mode. Every arithmetic endpoint is widened by one neighbor.
All inputs are exact decimals. A failure of a strict test aborts or subdivides.
"""
from decimal import Decimal as D, getcontext, ROUND_HALF_EVEN
getcontext().prec=32
getcontext().rounding=ROUND_HALF_EVEN
if not __debug__: raise RuntimeError("Enable assertions.")
class Interval:
    def __init__(s,l,r=None):
        s.l=D(l)
        s.r=s.l if r is None else D(r)
        assert s.l<=s.r
    def __neg__(s):return Interval(-s.r,-s.l)
    def __add__(s,y):
        y=iv(y)
        return wide(s.l+y.l,s.r+y.r)
    __radd__=__add__
    def __sub__(s,y):return s+(-iv(y))
    def __rsub__(s,y):return -s+iv(y)
    def __mul__(s,y):
        y=iv(y)
        p=(s.l*y.l,s.l*y.r,s.r*y.l,s.r*y.r)
        return wide(min(p),max(p))
    __rmul__=__mul__
    def __truediv__(s,y):
        y=iv(y)
        assert y.l>0
        return s*wide(1/y.r,1/y.l)
    def __rtruediv__(s,y):return iv(y)/s
def wide(l,r):return Interval(l.next_minus(),r.next_plus())
def iv(v):return v if isinstance(v,Interval) else Interval(v)
def ln(v):
    u=iv(v)
    assert u.l>0
    return wide(u.l.ln(),u.r.ln())
def sig(v):return 1/(1+wide((-v.r).exp(),(-v.l).exp()))
def mx(x,y):return Interval(max(x.l,y.l),max(x.r,y.r))
a,b,e,B,lam=map(iv,('.35','.65','.45','.95','.92'))
E=a+b*e
rho=(e-1)/e
kap=(e-1)/E
ld=ln('2.1')
def powers(x,n):
    z=iv(1)
    for j in range(n):
        yield z
        z=z*x
coeff=list(zip(powers(lam,9),powers(B,9)))
def derivatives(x,li,curvature):
    S=sig(x)
    logR=li+b*x
    A=sig(kap*logR)
    T=sig((logR-ld)/b)
    P=mx(A,T)
    if curvature and A.l<=T.r: return None
    terms=[]
    for c,weight in coeff:
        u=c*S
        if u.r<=P.l:
            terms.append(iv(0))
            continue
        if curvature and u.l<=P.r: return None
        if not curvature: u=mx(P,u)
        Z=logR+a*ln(u/(1-u))
        H=(1-S)/(1-u)
        if curvature:
            if Z.l<=(e*ld).r:return None
            w=sig(Z-ld)
            wp=w*(1-w)*(b+a*H)
            Ap=b*kap*A*(1-A)
            Hp=-(1-c)*S*(1-S)/((1-u)*(1-u))
            value=b*(Ap-wp)+a*Hp*(u-w)+a*H*(u*(1-S)-wp)
        else:
            w=mx(sig(rho*Z),sig(Z-ld))
            value=b*(P-w)+a*H*(u-w)
        terms.append(weight*value)
    return sum(terms),sum(terms[1:])
def certify(li,lo,hi,test,depth=0):
    vals=derivatives(Interval(lo,hi),li,test=='concave')
    if vals is not None:
        margin=min(z.l if test=='up' else -z.r for z in vals)
        if margin>0:
            return 1,margin
    assert depth<27,(lo,hi,test)
    mid=(lo+hi)/2
    n,s=certify(li,lo,mid,test,depth+1)
    m,t=certify(li,mid,hi,test,depth+1)
    return n+m,min(s,t)
def run(I,left,right):
    li=ln(I)
    h=e*ld-li
    d=(ld-li)/b
    pmin=sig((e-1)*ld)
    assert (coeff[-1][0]*lam*sig(d)).r<pmin.l
    assert (lam*sig(h)).l>sig(kap*(li+b*h)).r
    for lo,hi,test in [(h.l,D(left),'up'),(D(left),D(right),'concave'),(D(right),d.r,'down')]:
        count,margin=certify(li,lo,hi,test)
        print(I,test,lo,hi,'intervals',count,'margin',margin,flush=True)
if __name__=='__main__':
    run('1.05','.62','.65')
    run('1.40','.198','.214')

def verify_log(I,N):
    """Enclose (9) using cosh-ratio squared = M/[S + M(1-S)]^2."""
    M=iv('2.10')/iv(I)
    Sd=sig(ln(M)/b)
    Sh=M/(1+M)
    cc=list(powers(lam,N+2))
    assert (cc[N]*Sd).l>D('.5') and (cc[N+1]*Sd).r<D('.5')
    BB=[]
    Sm=[]
    for c in cc[:N+1]:
        s=mx(Sh,iv('.5')/c)
        Sm.append(s)
        H=(1-s)/(1-c*s)
        Q=a/2*(1+c*(H-(1-c)*s/((1-c*s)*(1-c*s))))
        BB.append(mx(iv(0),mx(Q,a-b*b)))
    for k in range(N+1):
        margins=[]
        Hk=(1-Sd)/(1-cc[k]*Sd)
        for m in range(k,N+1):
            left=a+sum(BB[k+1:m+1])
            z=(b+a*Hk)/(Sm[m]+M*(1-Sm[m]))
            margins.append((M*z*z-left).l)
        assert min(margins)>0
        print('log',I,'k',k,'lower bound on margin',min(margins))
if __name__=='__main__':
    verify_log('1.05',4)
    verify_log('1.40',3)
