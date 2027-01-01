"""Runs all experiments, statistics, tables and figures in order.
    python run_all.py            full size, the numbers of the article (estimated 8-9 hours on 2 cores)
    python run_all.py --quick    4 models per motif, only to test the code (numbers differ from the article)
    python run_all.py --stats    skips the experiments and uses the stored results in res/
Number of processes: JOBS=4 python run_all.py"""
import gzip, os, shutil, subprocess, sys, time
from pathlib import Path
H=Path(__file__).resolve().parent; env=dict(os.environ); quick="--quick" in sys.argv
if quick: env["N_SCM"]="4"
EXP=["run.py main","run.py n","run.py sigma","run.py alpha","run.py mlp","edge_errors.py","errtypes.py","extra.py sign","extra.py multi","extra.py coll","extra.py mc","extra.py notears",
     "extra2.py hide","extra2.py orient","extra2.py dcheck","extra3.py decide3","extra3.py hide3","extra3.py ext","extra4.py pick","extra4.py base","extra4.py addon","extra4.py inter","extra4.py err","extra4.py kci","extra5.py dags","extra5.py inter2","extra5.py resit","extra6.py refgcm","extra6.py fci","extra6.py truthcheck","extra7.py edges","extra7.py cond","extra7.py resitreg","extra7.py tunnel","extra8.py","extra9.py edges","extra9.py refx1","extra9.py tunnel","extra9.py splines","refute.py","sachs.py","sachs2.py"]
STAT=["analyze.py","restats.py","extra_stats.py","rev2b_stats.py","rev3_stats.py","rev6_stats.py","rev7_stats.py","rev8_stats.py","rev9_stats.py","rev10_stats.py","rev11_stats.py","rev12_stats.py","rev13_stats.py","rev14_stats.py","rev15_stats.py","rev16_stats.py","fig_design.py","figures.py"]      # figures.py last: only producer of Figures 2-4
if "--stats" not in sys.argv and any((H/"res").glob("*.csv*")): sys.exit("res/ is not empty. Move it first, so that stored results cannot hide an error, or use --stats.")
for z in ((H/"res").glob("*.csv.gz") if "--stats" in sys.argv else []):      # large result files are stored compressed
    if not z.with_suffix("").exists():
        with gzip.open(z,"rb") as i, open(z.with_suffix(""),"wb") as o: shutil.copyfileobj(i,o)
(H/"res").mkdir(exist_ok=True); (H/"logs").mkdir(exist_ok=True)
for c in ([] if "--stats" in sys.argv else EXP)+STAT:
    t=time.time(); f=H/"logs"/(c.replace(".py","").replace(" ","_")+".txt")
    with open(f,"w") as o: r=subprocess.run([sys.executable,str(H/"exp"/c.split()[0]),*c.split()[1:]],stdout=o,stderr=subprocess.STDOUT,env=env,cwd=H)
    print(f"{c:22s} {'ok' if r.returncode==0 else 'FAILED, see '+str(f)}  {time.time()-t:.0f} s",flush=True)
    if r.returncode: sys.exit(1)
