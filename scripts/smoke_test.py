"""Quick end-to-end check (about 1 minute): runs the full pipeline with a tiny budget.
Usage (from the project root):  python scripts/smoke_test.py"""
import os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(os.path.join(ROOT, "src"))
import numpy as np
import run

run.N_EP, run.N_EVAL, run.N_ZS = 3, 2, 2          # tiny budget: 3 episodes per stage, 2 evaluation layouts
t0 = time.time()
ref = run.references()
assert set(ref) == {"S0", "S1", "S2", "S3", "S4", "Terrain", "Visual", "Sensor", "Task", "Compositional"}
print(f"references ok ({time.time() - t0:.0f}s); oracle success on stage 0: {ref['S0']['ref_S']:.2f}")
for method in ["P", "B2", "B1", "P-ord"]:
    t = time.time(); lg = run.run(method, 1)
    assert lg["retention"].shape == (5, 5) and not np.isnan(lg["retention"]).any()
    assert len(lg["train"]) == 5 * run.N_EP and set(lg["zs"]) == set(ref) - {"S0", "S1", "S2", "S3", "S4"}
    print(f"{method:6s} ok ({time.time() - t:.0f}s): final-stage returns {np.round(lg['retention'][4], 1).tolist()}, "
          f"contexts committed {len(lg.get('triggers', []))}, latency {lg['latency_ms']:.2f} ms")
print(f"SMOKE TEST PASSED in {time.time() - t0:.0f}s")
