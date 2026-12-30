"""Check nonpower production and CES peak locations. Python 3, numpy, scipy."""
import numpy as np, csv
from scipy.optimize import brentq
from scipy.special import expit
def L(t):return np.logaddexp(t,-t)-np.log(2)
def peak(n,d,sig):
    rho=(sig-1)/(n+sig-1);cut=d/(1-rho)
    if rho<=0:return cut,max(cut,d/2)
    h=lambda x:L(n*x/2)-L(n*rho*x/2)+.5*np.log(rho)
    return cut,cut if h(cut)<=0 else brentq(h,0,cut)
def check():
    rows=[]
    for n in [1.2,1.8,2.5,4,9]:
        for d in [.04,.25,.7,1.2,2.]:
            for sig in [.05,.35,.8,1.,1.5,3.,8.]:
                cut,t=peak(n,d,sig)
                xs=np.linspace(0,max(3*d,cut+8/n),40001)
                F=lambda x:expit(n*x)-expit(n*np.maximum(x-d,(sig-1)/(n+sig-1)*x))
                vals=F(xs)
                assert abs(xs[vals.argmax()]-t)<=1.001*xs[1]
                assert min(np.diff(vals[xs<t]),default=0)>-1e-13
                assert max(np.diff(vals[xs>t]),default=0)<1e-13
                rows.append([n,d,sig,cut,t,expit(n*t),F(t)])
    print(len(rows),'CES peaks verified on grid')
    with open('peaks14.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow('n d sigma trade_cutoff peak_x peak_S displacement'.split());w.writerows(rows)
    b=.5;C=10.;m=1.5;d=.2
    H=lambda s:b*np.log(s/(1-s))+C*(s*s-2*s**3/3-1/6)
    f=lambda x:.5 if x==0 else brentq(lambda s:H(s)-m*x,.5,1-1e-12,xtol=1e-14)
    D=lambda x:f(x)-f(max(x-d,0))
    print('concave technology example',D(d),D(2*d))
    assert D(2*d)>D(d)
if __name__=='__main__':check()
