"""
cation_ordering_sensitivity.py
==============================
Sensitivity of the CHGNet results to the transition-metal arrangement in mixed-metal candidates.

run_chgnet_pool.py assigns the two metals of a binary candidate to the template's TM sites in ONE arrangement
(the first n0 sites in file order receive metal A). This script repeats the same protocol (redox-limited
Ewald desodiation, relaxation of both endpoints, same fmax/steps) for several other arrangements of the same
composition on the same sites and reports the spread of energy, voltage and volume change.

Run in the env that ran run_chgnet_pool.py (diffloadGPU), from the project root:
    python cation_ordering_sensitivity.py                      # default: 6 mixed candidates x (1 + 5) arrangements
    python cation_ordering_sensitivity.py --n_arr 5 --device cuda
    python cation_ordering_sensitivity.py --formulas "Na4Fe4Ni(P3O11)2,Na2Fe2Ni(PO4)3"

Needs: run_chgnet_pool.py, chgnet_tools.py, candidates_filtered.csv (root or mp_baseline/), mp_baseline/na_structures.pkl
Output: mp_baseline/cation_ordering_sensitivity.csv (one row per arrangement; arrangement 0 = the one used in the paper)
        mp_baseline/cation_ordering_summary.csv     (one row per candidate)
Results are cached per arrangement (…cache.json), so an interrupted run can simply be restarted.
"""
import argparse, itertools, json, pickle, sys, time, traceback
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "paches"))
import chgnet_tools as ct                                   # noqa: E402
import run_chgnet_pool as rp                                # noqa: E402
from pymatgen.core import Composition, Element              # noqa: E402

DEFAULT = ["Na4Fe4Ni(P3O11)2", "Na4CoNi2P4O15", "Na4CoNi4(P3O11)2", "Na4Fe4Co(P3O11)2", "Na2Fe2Ni(PO4)3", "Na4Fe2NiP4O15"]


def arrangements(n_sites, n_a, n_arr, seed):
    """arrangement 0 = first n_a sites get metal A (as in run_chgnet_pool.py); then up to n_arr other distinct ones."""
    base = tuple([0] * n_a + [1] * (n_sites - n_a)); out = [base]; seen = {base}
    from math import comb
    total = comb(n_sites, n_a)
    if total - 1 <= n_arr:                                  # few enough: enumerate all
        for pos in itertools.combinations(range(n_sites), n_a):
            a = tuple(0 if i in pos else 1 for i in range(n_sites))
            if a not in seen: seen.add(a); out.append(a)
        return out
    rng = np.random.default_rng(seed)
    while len(out) < n_arr + 1:
        a = tuple(rng.permutation(base).tolist())
        if a not in seen: seen.add(a); out.append(a)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--formulas", default=",".join(DEFAULT))
    ap.add_argument("--n_arr", type=int, default=5, help="additional arrangements per candidate")
    ap.add_argument("--fmax", type=float, default=0.05); ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    outdir = ROOT / "mp_baseline"; outdir.mkdir(exist_ok=True)
    cfile = next(p for p in [ROOT / "candidates_filtered.csv", outdir / "candidates_filtered.csv"] if p.exists())
    cand = pd.read_csv(cfile).set_index("formula_discharge")
    structs = pickle.load(open(outdir / "na_structures.pkl", "rb")); tmap = rp.build_template_map(structs)
    calc, dev = ct.get_calculator(args.device); print(f"CHGNet on {dev}", flush=True)
    cache_file = outdir / "cation_ordering_sensitivity.cache.json"
    cache = json.load(open(cache_file)) if cache_file.exists() else {}
    e_na = cache.get("__E_Na__") or ct.na_reference_energy(calc); cache["__E_Na__"] = e_na
    rows = []; t0 = time.time()
    for f in [x.strip() for x in args.formulas.split(",") if x.strip()]:
        if f not in cand.index:
            print(f"!! {f} not in {cfile.name}, skipped"); continue
        c = cand.loc[f]; frac = float(c["frac_removable"])
        S0, src = rp.make_discharged(f, structs, tmap, c.get("template_battery_id"))
        comp = Composition(f).get_el_amt_dict(); tms = [x for x in ct.TM if comp.get(x, 0) > 0]
        if S0 is None or len(tms) != 2:
            print(f"!! {f}: not a binary-metal candidate with a template, skipped"); continue
        idx = [i for i, s in enumerate(S0) if s.specie.symbol in tms]
        n_a = sum(1 for i in idx if S0[i].specie.symbol == tms[0])
        arrs = arrangements(len(idx), n_a, args.n_arr, args.seed)
        print(f"\n{f}: {len(S0)} atoms, {len(idx)} TM sites ({n_a} {tms[0]} / {len(idx)-n_a} {tms[1]}), {len(arrs)} arrangements, Na removed {frac:.2f}", flush=True)
        for k, a in enumerate(arrs):
            key = f"{f}|{''.join(map(str, a))}"
            try:
                if key not in cache:
                    S = S0.copy()
                    for i, lab in zip(idx, a): S[i] = Element(tms[0] if lab == 0 else tms[1])
                    Sc, n_rm, how = ct.desodiate(S, frac, seed=args.seed)
                    Sd_r, Ed, nd, cd = ct.relax(S, calc, args.fmax, args.steps)
                    Sc_r, Ec, nc, cc = ct.relax(Sc, calc, args.fmax, args.steps)
                    rec = dict(e_per_atom_discharged=Ed / len(Sd_r), e_per_atom_charged=Ec / len(Sc_r), converged=bool(cd and cc),
                               voltage_chgnet=ct.average_voltage(Ed, Ec, n_rm, e_na), desodiation_method=how)
                    rec.update({k_: v for k_, v in ct.lattice_strain(Sd_r, Sc_r).items()})
                    cache[key] = rec; json.dump(cache, open(cache_file, "w"))
                rec = cache[key]
                rows.append(dict(formula_discharge=f, arrangement=k, is_paper_arrangement=(k == 0), n_atoms=len(S0), n_tm_sites=len(idx), status="ok", **rec))
                print(f"   arr {k}: E_dis = {rec['e_per_atom_discharged']:.4f} eV/atom  V = {rec['voltage_chgnet']:.2f} V  dV = {rec['signed_dV']:+.3f}  ({(time.time()-t0)/60:.1f} min)", flush=True)
            except Exception as e:
                rows.append(dict(formula_discharge=f, arrangement=k, status=f"fail:{type(e).__name__}", error=traceback.format_exc()[-300:])); print(f"   arr {k} FAILED: {e}", flush=True)
            pd.DataFrame(rows).to_csv(outdir / "cation_ordering_sensitivity.csv", index=False)
    df = pd.DataFrame(rows); ok = df[df.status == "ok"] if len(df) else df
    if len(ok):
        g = ok.groupby("formula_discharge")
        ref = ok[ok.arrangement == 0].set_index("formula_discharge")
        summ = pd.DataFrame(dict(n_arr=g.size(),
                                 E_paper_minus_min_meV=(ref.e_per_atom_discharged - g.e_per_atom_discharged.min()) * 1000,
                                 E_range_meV=(g.e_per_atom_discharged.max() - g.e_per_atom_discharged.min()) * 1000,
                                 V_paper=ref.voltage_chgnet, V_min=g.voltage_chgnet.min(), V_max=g.voltage_chgnet.max(),
                                 absdV_paper=ref.abs_dV, absdV_min=g.abs_dV.min(), absdV_max=g.abs_dV.max()))
        summ.to_csv(outdir / "cation_ordering_summary.csv"); pd.set_option("display.width", 200); print("\n", summ.round(3).to_string())
    print(f"\nwritten: {outdir / 'cation_ordering_sensitivity.csv'} and cation_ordering_summary.csv")


if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()
    main()
