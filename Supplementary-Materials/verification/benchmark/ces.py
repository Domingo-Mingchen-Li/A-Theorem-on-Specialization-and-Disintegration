"""Independent CES evaluation and derivative root locations for the certified cases."""
from math import log,exp
import csv
from scipy.special import expit as sig, logit
from scipy.optimize import brentq
from theory import B,D,c,CE,a,b
e=.45
rho=(e-1)/e
E=a+b*e
kap=(e-1)/E
def opt(R,tau): return max(sig(kap*log(R)),sig(log(R/tau)/b))
def utility(u,R):
    y=R*u**a
    z=(1-u)**a
    if y/z>D**e:
        y=(y+D*z)/(1+D**(1-e))
        z=y/D**e
    return log((y**rho+z**rho)/2)/rho
def evaluate(x,I):
    R=I*exp(b*x)
    S=opt(R,I)
    P=opt(R,D)
    active=[]
    deriv=[]
    for t in range(30):
        u=c(t)*S
        if u<=P:break
        Z=log(R)+a*logit(u)
        w=max(sig(rho*Z),sig(Z-log(D)))
        H=(1-S)/(1-u)
        deriv.append(B**t*(b*(P-w)+a*H*(u-w)))
        active.append(B**t*(utility(P,R)-utility(u,R)))
    return [sum(deriv),sum(deriv[1:]),sum(active),sum(active[1:]),S,P]
if __name__=='__main__':
    with open('ces.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow('I R inherited target full_CE future_contrib_CE'.split())
        for I in (1.05,1.4):
            for k in (0,1):
                r=brentq(lambda x:evaluate(x,I)[k],e*log(D)-log(I),log(D/I)/b)
                A=evaluate(r,I)
                print('I, k, x, R, S, target, CE%, future fraction:',I,k,r,I*exp(b*r),A[4],A[5],CE(A[2+k]),A[3]/A[2])
            for n in range(1001):
                R=1+.005*n
                x=log(R/I)/b
                q=evaluate(x,I)
                w.writerow([I,R,q[4],q[5],CE(q[2]),CE(q[3])])
                if n%5==0 and R>I**E:
                    for k in (0,1):
                        fp=(evaluate(x+1e-6,I)[k+2]-evaluate(x-1e-6,I)[k+2])/2e-6
                        assert abs(fp-q[k])<1e-7,(R,k,fp,q[k])
