"""Regenerate results offline. Use --exact for the two certificate runs."""
import argparse, os, subprocess, sys, shutil, tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
GROUPS={'benchmark':'certificate theory ces','allocation':'numerical checks plot',
        'network':'test_ge netcheck heterogeneous clocks audit',
        'locations':'verify results triorun sweep','static':'check14 check16 plot16'}
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--exact',action='store_true')
    p.add_argument('--group',choices=list(GROUPS))
    p.add_argument('--out',type=Path,default=ROOT/'results')
    args=p.parse_args()
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLBACKEND='Agg',PYTHONDONTWRITEBYTECODE='1')
    env.pop('PYTHONOPTIMIZE',None)
    for group,steps in GROUPS.items():
        if args.group and args.group!=group: continue
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)/group
            shutil.copytree(ROOT/'verification'/group,d)
            for name in steps.split():
                if args.exact and name not in ('certificate','verify'):continue
                print(group,name,flush=True)
                with (d/(name+'.txt')).open('w') as f:
                    subprocess.run([sys.executable,name+'.py'],cwd=d,env=env,stdout=f,check=True)
            for x in d.iterdir():
                if x.suffix not in ['.csv','.txt','.tex','.pdf','.png'] or not x.stat().st_size:continue
                dest=args.out/group
                dest.mkdir(exist_ok=True,parents=True)
                shutil.copy2(x,dest/x.name)
if __name__=='__main__':main()
