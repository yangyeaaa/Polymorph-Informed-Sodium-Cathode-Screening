"""
ehull_candidates_v2.py
======================
Self-consistent CHGNet convex hull for the CHGNet-validated shortlist (top 20 by ML rank among the 86
candidates with |dV| <= 0.05 and 2.5 <= V_CHGNet <= 4.5 V). Thin wrapper around ehull_validate.main():
same reference selection, same relaxation cache, only the input/output files change.

Run in the mlip env (needs mp-api + chgnet, CPU):
    set MP_API_KEY=...
    python ehull_candidates_v2.py
Output: mp_baseline/ehull_validation_v4.csv
Interpret E_hull with the leave-one-out error bar from ehull_loo_control.py (SD 0.009 eV/atom -> +/-0.02).
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "paches"))
import ehull_validate as ev

ev.VALIDATION_CSV = str(ROOT / "mp_baseline" / "hull_input_v4.csv")
ev.OUT = str(ROOT / "mp_baseline" / "ehull_validation_v4.csv")
ev.N_HULL = 10
ev.DEVICE = "cpu"

if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()
    ev.main()
