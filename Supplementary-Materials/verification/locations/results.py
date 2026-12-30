from union import *
from verify import check,F
import csv
def case(r):
    return triple(np.arctanh([.1,.4,.8]),sig=[-1,1,-1],r=r,d=log(1.3))
if __name__=='__main__':
    rows=[]
    with open('ranktable.tex','w') as out:
        print(r'\begin{tabular}{@{}rcrrrr@{}}\toprule $r$ & Location & $w_A$ & $w_{B_i}$ & $100 W_i$ bounds & CE (\%)\\ \midrule',file=out)
        for r,br in [(.1,check(F(1,10),[-10351211,-10351211,-16757410,-4551004],[0,1,2])),
                     (2.5,check(F(5,2),[11960547,11960547,-5587694,12697470],[0,2,1]))]:
            u=case(r).run(55,True)
            u2=case(r).run(105,True)
            assert np.max(abs(u.own-u2.own))<1e-12
            for i,label in enumerate('LMH'):
                lo,hi=np.array(br[i])/1e4
                assert lo<u.own[i]*100<hi
                print(f'{r} & {label} & {u.W0[0]:.5f} & {u.W0[i+1]:.5f} & $[{lo:.4f},{hi:.4f}]$ & {u.ce[i]:.5f}'+r'\\',file=out)
                rows.append([r,label,u.p[i],u.hh[i],u.I[i],u.A[i],u.W0[0],u.W0[i+1],lo,hi,u.ce[i]])
            print('r=',r,'CE %',u.ce,'55 vs 105',np.max(abs(u.own-u2.own)))
        print(r'\bottomrule\end{tabular}',file=out)
    with open('trios.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow('r location share HHI income A wA wBi low_log_percent high_log_percent CE_percent'.split());w.writerows(rows)
