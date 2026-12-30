"""Evaluate analytic bounds and exact paths in the symmetric benchmark."""
from math import log, exp, cosh, expm1
import csv
from scipy.optimize import brentq
from scipy.special import expit as sig, logit
a=.35
b=1-a
delta=.08
B=.95
D=2.10

def c(t): return (1-delta)**t
def utility(s,R,tau):
    y=R*s**a
    z=(1-s)**a
    if y<=tau*z: return .5*log(y*z)
    return log(y+tau*z)-log(2)-.5*log(tau)
def opt(R,tau): return sig(max(0.,log(R/tau))/b)
def CE(L): return 100*expm1((1-B)*L)
def path(R,I):
    S=opt(R,I)
    P=opt(R,D)
    row=[]
    for t in range(1000):
        u=c(t)*S
        if u<=P: break
        gap=utility(P,R,D)-utility(u,R,D)
        assert gap>=-1e-13
        row.append(B**t*gap)
    return row
def maxdate(d):
    return max(t for t in range(1000) if c(t)*sig(d)>.5)
def derivative(x,h,d,t):
    S=sig(x)
    u=c(t)*S
    if u<=.5: return 0.
    w=sig(b*(x-d)+a*logit(u))
    H=(1-S)/(1-u)
    return a*H*(u-.5) if w<.5 else b*(.5-w)+a*H*(u-w)
def bound(h,d,k,m):
    """Worst-case slack for a segment with last active date m.
    All continuation weights relative to k bounded above by one."""
    Sm=max(sig(h),.5/c(m))
    xm=logit(Sm)
    Hk=(1-sig(d))/(1-c(k)*sig(d))
    right=(cosh(xm/2)/cosh((xm-h)/2)*(b+a*Hk))**2
    left=a
    for t in range(k+1,m+1):
        s=max(sig(h),.5/c(t))
        H=(1-s)/(1-c(t)*s)
        A=a/2*(1+c(t)*(H-(1-c(t))*s/(1-c(t)*s)**2))
        left+=max(A,a-b*b,0.)
    return left,right,right-left
def peaks(I):
    h=log(D/I)
    d=h/b
    N=maxdate(d)
    print('I',I,'R0',I*exp(b*h),'S0',sig(h),'Sd',sig(d),'N',N)
    for k in range(N+1):
        slack,m=min((bound(h,d,k,j)[2],j) for j in range(k,N+1))
        print('bounds k, m, left, right, min slack:',k,m,*bound(h,d,k,m))
        assert slack>0
    for label,k,last in [('impact',0,0)]+[('tail',i,N) for i in range(N+1)]:
        def fn(x): return sum(B**t*derivative(x,h,d,t) for t in range(k,last+1))
        root=brentq(fn,h,d) if fn(h)>0 else brentq(fn,brentq(lambda x:b*(x-d)+a*logit(c(k)*sig(x)),h,d),d)
        R=I*exp(b*root)
        ls=path(R,I)
        L=sum(ls[k:last+1])
        print(label,k,'R, S, CE, future fraction:',R,sig(root),CE(L),sum(ls[1:])/sum(ls))
        if k==0 and last==N: print('terms',ls)
        assert abs(fn(root))<1e-10
        def obj(r):return sum(path(r,I)[k:last+1])
        assert obj(R-1e-4)<L and obj(R+1e-4)<L
        assert abs((obj(R*exp(b*1e-5))-obj(R*exp(-b*1e-5)))/2e-5)<1e-8
    for j in range(1,200):
        x=h+(d-h)*j/200
        for t in range(N+1):
            def one(q):
                terms=path(I*exp(b*q),I)
                return terms[t]/B**t if len(terms)>t else 0.
            assert abs((one(x+1e-6)-one(x-1e-6))/2e-6-derivative(x,h,d,t))<2e-8
    for R in (2.11,3.,10.,100.,5000.):
        r=log(R/D)/b
        F=lambda u:log(1+exp(u))
        assert abs(path(R,I)[0]-(b*F(r)+a*F(r+d)-F(r+a*d)))<5e-14
if __name__=='__main__':
    for I in (1.05,1.4): peaks(I)
    with open('benchmark.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow('I R inherited target full_CE impact_contrib_CE future_contrib_CE PV_excess_over_shallow'.split())
        for I in (1.05,1.4):
            for j in range(1001):
                R=1+.005*j
                ls=path(R,I)
                gap=sum(ls)-sum(path(R,1.4))
                assert gap>-1e-11
                w.writerow([I,R,opt(R,I),opt(R,D),CE(sum(ls)),CE(sum(ls[:1])),CE(sum(ls[1:])),gap])
    for I in (1.05,1.40):
        R=I*(7/3)**b
        assert abs(opt(R,I)-.7)<1e-14
        print('matched share, I, R, P, CE%, future CE%:',.7,I,R,opt(R,D),CE(sum(path(R,I))),CE(sum(path(R,I)[1:])))
