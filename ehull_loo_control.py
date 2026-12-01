"""
ehull_loo_control.py
====================
LEAVE-ONE-OUT positive control for the self-consistent CHGNet convex hull.

Why: in ehull_control.py the six control oxides are MP-stable, so their own MP entries are Tier-1
"mandatory hull-defining phases" of the reference set. Their CHGNet E_hull is therefore ~0 by
construction (the same structure relaxed twice), which is why Table S12 shows deviations of
+/-0.0005 eV/atom. That test cannot detect a biased hull.

Here each control phase is evaluated against a hull built WITHOUT any entry of its own composition,
on both energy scales:
    E_hull^MP(LOO)      from the MP pre-hull (GGA/GGA+U corrected energies) with the same exclusion,
    E_hull^CHGNet(LOO)  from the all-CHGNet hull with the same exclusion.
For a stable phase both are negative (the phase lies below the hull of the other compositions);
the difference CHGNet - MP, over a set of controls that includes PHOSPHATES (the candidates are
phosphates; the old controls were all oxides), is the error bar that Table 3 must carry.

Reuses the helpers and the relaxation cache of ehull_validate.py (same directory).
The Materials Project API key is read from the MP_API_KEY environment variable.

Usage: python ehull_loo_control.py [--n_per_tm 3] [--device cpu]
Output: mp_baseline/ehull_loo_control.csv
"""
import argparse, json, os, pickle, sys, time, traceback, warnings
from pathlib import Path
import numpy as np, pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "paches"))
import utils                                                        # noqa: E402
from ehull_validate import (clean_structure, to_primitive, select_reference_phases,   # noqa: E402
                            fetch_gga_entries, RELAX_CACHE_FILE, FMAX, STEPS, TM)
from pymatgen.core import Composition                               # noqa: E402
from pymatgen.entries.computed_entries import ComputedEntry         # noqa: E402
from pymatgen.analysis.phase_diagram import PhaseDiagram            # noqa: E402

OUT = ROOT / "mp_baseline" / "ehull_loo_control.csv"
log = utils.log
POLY = {"P", "S", "Si", "B", "As", "C"}


def choose_controls(tr, structs, n_per_tm):
    """MP on-hull training discharged phases, up to n_per_tm per TM, polyanionic first then oxides."""
    stab = next(c for c in tr.columns if "stability" in c.lower() and "discharge" in c.lower())
    rows = []
    for _, r in tr.iterrows():
        try:
            els = {e.symbol for e in Composition(r.formula_discharge).elements}
        except Exception:
            continue
        tms = els & set(TM)
        if len(tms) != 1 or r.battery_id not in structs or r[stab] > 1e-6:
            continue
        rows.append(dict(battery_id=r.battery_id, formula=r.formula_discharge, tm=next(iter(tms)),
                         polyanionic=bool(els & POLY), n_atoms=len(structs[r.battery_id]), mp_e_hull=float(r[stab])))
    c = pd.DataFrame(rows).sort_values(["tm", "polyanionic", "n_atoms"], ascending=[True, False, True])
    return c.groupby("tm").head(n_per_tm).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_per_tm", type=int, default=3)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max_atoms", type=int, default=120)
    args = ap.parse_args()

    tr = utils.load_and_filter(ROOT / "mp_baseline" / "na_electrodes.csv")
    structs = pickle.load(open(ROOT / "mp_baseline" / "na_structures.pkl", "rb"))
    controls = choose_controls(tr, structs, args.n_per_tm)
    controls = controls[controls.n_atoms <= args.max_atoms]
    log(f"{len(controls)} controls: {controls.formula.tolist()}")

    import torch
    import chgnet.utils.common_utils as _cu
    _cu.cuda_devices_sorted_by_free_mem = lambda: [0]
    from chgnet.model.dynamics import CHGNetCalculator
    from ase.optimize import FIRE
    try:
        from ase.filters import FrechetCellFilter as FILT
    except Exception:
        from ase.constraints import ExpCellFilter as FILT
    from pymatgen.io.ase import AseAtomsAdaptor
    from mp_api.client import MPRester
    key = os.environ.get("MP_API_KEY")
    if not key:
        sys.exit("export MP_API_KEY first")
    dev = "cuda" if (args.device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    calc = CHGNetCalculator(use_device=dev)

    cache = json.load(open(RELAX_CACHE_FILE)) if os.path.exists(RELAX_CACHE_FILE) else {}
    def dump(): json.dump(cache, open(RELAX_CACHE_FILE, "w"))

    def relaxed_entry(struct, key_, label):
        if key_ in cache:
            r = cache[key_]; return ComputedEntry(Composition(r["comp"]), r["E"], entry_id=key_)
        s0 = to_primitive(clean_structure(struct)); t0 = time.time()
        atoms = AseAtomsAdaptor.get_atoms(s0); atoms.calc = calc
        FIRE(FILT(atoms), logfile=None).run(fmax=FMAX, steps=STEPS)
        E = float(atoms.get_potential_energy()); Sr = AseAtomsAdaptor.get_structure(atoms)
        log(f"      {label} ({len(s0)} atoms) relaxed in {time.time()-t0:.0f}s [{E/len(s0):+.3f} eV/atom]")
        cache[key_] = {"comp": str(Sr.composition), "E": E, "fallback": 0}; dump()
        return ComputedEntry(Sr.composition, E, entry_id=key_)

    recs = []
    with MPRester(key) as mpr:
        for i, c in controls.iterrows():
            f, bid = c.formula, c.battery_id
            red = Composition(f).reduced_formula
            rec = dict(formula=f, battery_id=bid, tm=c.tm, polyanionic=c.polyanionic, mp_e_hull_tabulated=c.mp_e_hull)
            log(f"[{i+1}/{len(controls)}] {f}")
            try:
                S = structs[bid]; elems = {e.symbol for e in S.composition.elements}
                entries = fetch_gga_entries(mpr, elems, logf=lambda m: None)
                refs = select_reference_phases(entries, elems, logf=lambda m: None)
                same = [e for e in entries if e.composition.reduced_formula == red]
                loo_refs = [e for e in refs if e.composition.reduced_formula != red]
                rec.update(n_refs=len(refs), n_refs_loo=len(loo_refs), n_same_composition_entries=len(same))
                # MP-side LOO hull energy (corrected MP energies, same selection rule)
                if same:
                    own = min(same, key=lambda e: e.energy_per_atom)
                    pd_mp = PhaseDiagram([e for e in entries if e.composition.reduced_formula != red])
                    rec["mp_e_hull_loo"] = float(pd_mp.get_decomp_and_e_above_hull(own, allow_negative=True)[1])
                # CHGNet LOO hull
                cg = [relaxed_entry(e.structure, str(getattr(e, "entry_id", None) or str(e.composition) + str(round(e.energy, 3))),
                                    f"ref {e.composition.reduced_formula}") for e in loo_refs]
                pd_cg = PhaseDiagram(cg)
                ce = relaxed_entry(S, f"ctrl::{bid}", f"control {f}")
                dec, eh = pd_cg.get_decomp_and_e_above_hull(ce, allow_negative=True)
                rec.update(chgnet_e_hull_loo=float(eh),
                           decomposition=", ".join(f"{p.composition.reduced_formula}:{x:.2f}" for p, x in dec.items()))
                # non-LOO value for the record (documents the circularity of the old control)
                if same:
                    cg_full = cg + [relaxed_entry(e.structure, str(getattr(e, "entry_id", None)), f"ref {red}") for e in refs
                                    if e.composition.reduced_formula == red]
                    rec["chgnet_e_hull_including_self"] = float(PhaseDiagram(cg_full).get_decomp_and_e_above_hull(ce, allow_negative=True)[1])
                if "mp_e_hull_loo" in rec:
                    rec["delta_chgnet_minus_mp"] = rec["chgnet_e_hull_loo"] - rec["mp_e_hull_loo"]
                rec["status"] = "ok"
                log(f"   MP LOO {rec.get('mp_e_hull_loo', float('nan')):+.4f}  CHGNet LOO {eh:+.4f}  "
                    f"(incl. self {rec.get('chgnet_e_hull_including_self', float('nan')):+.4f})")
            except Exception as e:
                rec.update(status=f"fail:{type(e).__name__}", error=traceback.format_exc()[-300:]); log(f"   FAILED: {e}")
            recs.append(rec)
            pd.DataFrame(recs).to_csv(OUT, index=False)
    d = pd.DataFrame(recs); ok = d[d.status == "ok"]
    if "delta_chgnet_minus_mp" in ok:
        x = ok.delta_chgnet_minus_mp.dropna()
        log(f"CHGNet - MP hull energy over {len(x)} controls: mean {x.mean():+.4f}, SD {x.std(ddof=1):.4f}, "
            f"MAE {x.abs().mean():.4f} eV/atom  (polyanionic: {ok[ok.polyanionic].delta_chgnet_minus_mp.abs().mean():.4f}, "
            f"oxide: {ok[~ok.polyanionic].delta_chgnet_minus_mp.abs().mean():.4f})")
        log("-> use ~2 x SD as the half-width of the stability classes in Table 3")


if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()
    main()
