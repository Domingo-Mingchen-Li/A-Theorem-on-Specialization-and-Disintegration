"""Sufficient inequalities in Section 5 and sensitivity to lock duration."""
from union import *
import csv
def analytic(u,delta):
    a,k,d,beta,m,n=u.a,u.k,u.d,u.beta,u.m,u.n
    y=u.y;T=np.tanh(y);I=u.I
    assert np.all(np.diff(y)>0) and u.sig[1]*u.sig[2]==-1 and y[2]>n*d
    assert 2*y[0]/m<delta<d and k<.5
    margins=[]
    for s in [1,-1]:
        ix=u.sig==s
        margins.append(I[ix]@(np.exp(-k*m*d-delta/2)*np.tanh(np.maximum(y[ix]-n*delta/2,0))-np.exp(-d+delta/2)*T[ix]))
    assert min(margins)>0
    B=np.tanh(y[2]-n*d)*np.array([np.exp(-m*d)*I[2]/I[1],1])
    R=T[1:][::-1]/B
    h=T[1:]**2*T[1:][::-1]/sum(T[1:])
    r=beta*k;C=(1+R)/(1-r+r*h)-R/(1-r)
    assert min(C)>0
    def D(v):
        return (a*L(y)-L(np.maximum(0,y-m*v/2))+(1-a)*L(np.maximum(0,y-n*v/2)))/m
    U_l=a*L(y[0])/m/(1-r)
    U_h=(D(2*d)[2]+.5*log(T[2]/B[1]))/(1-r)
    lower=np.r_[(1-beta)*U_l,(1-beta)*C*D(delta)[1:]]
    upper=np.array([U_l,np.inf,U_h])
    return lower,upper,margins,C
def schedule_test():
    data=[]
    for yL in [.001,.005]:
        u=triple([yL,np.arctanh(.4),7.],sig=[-1,1,-1],r=1,d=log(1.3))
        lo,hi,margins,C=analytic(u,.030)
        print('yL',yL,'shares',u.p,'W x 100 bounds',100*lo,100*hi, 'margin',min(margins),'C',C)
        for length in [1,5,15]:
            u.run(80,True,schedule=[1.]*length)
            assert np.all(u.own>=lo-1e-12) and np.all(u.own<=hi+1e-12)
            print('locked',length,'CE',u.ce)
            data.append([yL,*u.p,length,*u.ce])
    with open('schedules.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow('yL S_L S_M S_H lock_dates CE_L CE_M CE_H'.split());w.writerows(data)
if __name__=='__main__':schedule_test()
