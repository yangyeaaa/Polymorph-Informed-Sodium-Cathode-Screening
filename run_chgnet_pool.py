"""
run_chgnet_pool.py
==================
CHGNet strain + voltage for a candidate pool, with the degree of desodiation set by the redox limit
instead of removing every Na (the previous mlip_validate.py removed ALL Na, which pushed Co/Ni/Cu to 4+).

Input  : a CSV with at least `formula_discharge`; optional `template_battery_id`, `frac_removable`.
         - If `frac_removable` is absent it is computed here from chgnet_tools.redox_limited_na_removal
           (candidates whose discharged state is not chemically admissible are skipped and flagged).
         - If `template_battery_id` is absent the source structure is the first training compound with the
           same framework (same rule as mlip_validate.py).
Output : <out>.csv with, per candidate: oxidation states, Na removed, relaxed energies, signed and absolute
         volume change, per-axis and principal strains, anisotropy, CHGNet average voltage, convergence flags.
         Optionally (--full) the old full-desodiation protocol is run alongside for comparison.
Resumable through a JSON cache keyed by (formula, protocol).

Usage (project root, mlip env):
    python run_chgnet_pool.py --candidates mp_baseline/candidates_filtered.csv --out mp_baseline/chgnet_pool.csv
    python run_chgnet_pool.py --candidates mp_baseline/mlip_validation.csv --out mp_baseline/chgnet_old30.csv --full
"""
import argparse, json, pickle, sys, time, traceback, warnings
from pathlib import Path
import numpy as np, pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "paches"))
import utils                                   # noqa: E402
import chgnet_tools as ct                      # noqa: E402
from pymatgen.core import Composition, Element  # noqa: E402

ALLOWED = {"Na", "O", "P", "S", "F", "Si", "As", "B"}
log = utils.log


# ---------------- template -> source structure (same rule as mlip_validate.py) ----------------
def to_template(formula):
    try:
        d = dict(Composition(formula).reduced_composition.get_el_amt_dict())
    except Exception:
        return None
    tms = [t for t in ct.TM if d.get(t, 0) > 0]
    others = {e: a for e, a in d.items() if e not in ct.TM}
    if len(tms) != 1 or any(e not in ALLOWED for e in others) or not others:
        return None
    return (frozenset(others.items()), d[tms[0]])


def build_template_map(structs):
    tr = utils.load_and_filter(ROOT / "mp_baseline" / "na_electrodes.csv")
    tmap = {}
    for _, row in tr.iterrows():
        t = to_template(row.formula_discharge)
        if t is None or row.battery_id not in structs:
            continue
        d = Composition(row.formula_discharge).get_el_amt_dict()
        dom = max([(x, d[x]) for x in ct.TM if d.get(x, 0) > 0], key=lambda z: z[1])[0]
        tmap.setdefault(t, []).append((row.battery_id, dom))
    return tmap


def make_discharged(formula, structs, tmap, template_bid=None):
    comp = Composition(formula).get_el_amt_dict()
    tms = [(x, comp[x]) for x in ct.TM if comp.get(x, 0) > 0]
    t = to_template(formula)
    if t is None and len(tms) == 2:
        d = dict(Composition(formula).reduced_composition.get_el_amt_dict())
        others = {e: a for e, a in d.items() if e not in ct.TM}
        t = (frozenset(others.items()), d.get(tms[0][0], 0) + d.get(tms[1][0], 0))
    if template_bid is not None and template_bid in structs:
        src_bid = template_bid
        d = structs[src_bid].composition.get_el_amt_dict()
        src_dom = max([(x, d[x]) for x in ct.TM if d.get(x, 0) > 0], key=lambda z: z[1])[0]
    elif t in tmap:
        src_bid, src_dom = tmap[t][0]
    else:
        return None, None
    S = ct.clean_structure(structs[src_bid])
    if len(tms) == 1:
        S.replace_species({Element(src_dom): Element(tms[0][0])})
    else:
        idx = [i for i, s in enumerate(S) if s.specie.symbol == src_dom]
        n0 = max(1, int(round(len(idx) * tms[0][1] / (tms[0][1] + tms[1][1]))))
        for j, i in enumerate(idx):
            S[i] = Element(tms[0][0] if j < n0 else tms[1][0])
    return S, src_bid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--full", action="store_true", help="also run the old full-desodiation protocol")
    ap.add_argument("--fmax", type=float, default=0.05)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max_atoms", type=int, default=160)
    args = ap.parse_args()

    cand = pd.read_csv(args.candidates)
    structs = pickle.load(open(ROOT / "mp_baseline" / "na_structures.pkl", "rb"))
    tmap = build_template_map(structs)
    calc, dev = ct.get_calculator(args.device)
    log(f"CHGNet on {dev}; {len(cand)} candidates; templates {len(tmap)}")
    cache_file = Path(args.out).with_suffix(".cache.json")
    cache = json.load(open(cache_file)) if cache_file.exists() else {}
    e_na = cache.get("__E_Na__") or ct.na_reference_energy(calc)
    cache["__E_Na__"] = e_na
    log(f"E(Na, bcc) = {e_na:.4f} eV/atom")

    def run_protocol(S, frac, seed, tag):
        key = f"{tag}"
        if key in cache:
            return cache[key]
        rec = {}
        Sc, n_rm, how = ct.desodiate(S, frac, seed=seed)
        rec.update(n_na_removed_cell=n_rm, desodiation_method=how, charged_formula=Sc.composition.reduced_formula)
        Sd_r, Ed, nd, cd = ct.relax(S, calc, args.fmax, args.steps)
        Sc_r, Ec, nc, cc = ct.relax(Sc, calc, args.fmax, args.steps)
        rec.update(E_discharged=Ed, E_charged=Ec, e_per_atom_discharged=Ed / len(Sd_r), steps_dis=nd, steps_cha=nc,
                   converged=bool(cd and cc), V_discharged=Sd_r.volume, V_charged=Sc_r.volume,
                   vol_drift_discharged=abs(Sd_r.volume - S.volume) / S.volume,
                   voltage_chgnet=ct.average_voltage(Ed, Ec, n_rm, e_na))
        rec.update(ct.lattice_strain(Sd_r, Sc_r))
        rec["discharged_cif"] = Sd_r.to(fmt="cif"); rec["charged_cif"] = Sc_r.to(fmt="cif")
        cache[key] = rec
        json.dump(cache, open(cache_file, "w"))
        return rec

    rows = []
    t0 = time.time()
    for i, c in cand.iterrows():
        f = c.formula_discharge
        base = dict(formula_discharge=f, framework=c.get("framework"))
        try:
            red = ct.redox_limited_na_removal(f)
            if red is None:
                rows.append({**base, "status": "rejected_oxidation_state"}); continue
            base.update(ox_discharged=json.dumps(red["ox_discharged"]), frac_removable=red["frac_removable"],
                        n_removable_per_fu=red["n_removable"])
            frac = float(c["frac_removable"]) if "frac_removable" in c and pd.notna(c["frac_removable"]) else red["frac_removable"]
            if frac <= 0:
                rows.append({**base, "status": "no_redox_capacity"}); continue
            S, src = make_discharged(f, structs, tmap, c.get("template_battery_id") if "template_battery_id" in c else None)
            if S is None:
                rows.append({**base, "status": "no_template_structure"}); continue
            if len(S) > args.max_atoms:
                rows.append({**base, "status": f"cell_too_large({len(S)})"}); continue
            base.update(template_battery_id=src, n_atoms=len(S))
            log(f"[{i+1}/{len(cand)}] {f}  (frac Na removed {frac:.2f}, {len(S)} atoms, template {src})")
            rec = run_protocol(S, frac, seed=i, tag=f"{f}|redox")
            out = {**base, "status": "ok", **{k: v for k, v in rec.items() if not k.endswith("_cif")}}
            if args.full:
                recf = run_protocol(S, 1.0, seed=i, tag=f"{f}|full")
                out.update({f"full_{k}": v for k, v in recf.items() if k in ("signed_dV", "abs_dV", "anisotropy", "voltage_chgnet", "converged")})
            rows.append(out)
            log(f"    dV = {rec['signed_dV']:+.3f}  anisotropy = {rec['anisotropy']:.3f}  V = {rec['voltage_chgnet']:.2f} V"
                f"  ({(time.time()-t0)/60:.1f} min)")
        except Exception as e:
            rows.append({**base, "status": f"fail:{type(e).__name__}", "error": traceback.format_exc()[-400:]})
            log(f"    FAILED: {e}")
        pd.DataFrame(rows).to_csv(args.out, index=False)
    # CIFs for the SI / repository
    cif_dir = Path(args.out).with_suffix("") ; cif_dir.mkdir(exist_ok=True)
    for key, rec in cache.items():
        if isinstance(rec, dict) and "discharged_cif" in rec:
            name = key.replace("|", "_").replace("(", "").replace(")", "")
            (cif_dir / f"{name}_discharged.cif").write_text(rec["discharged_cif"])
            (cif_dir / f"{name}_charged.cif").write_text(rec["charged_cif"])
    df = pd.DataFrame(rows)
    log(f"done: {df.status.value_counts().to_dict()}  -> {args.out}; CIFs in {cif_dir}/")


if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()
    main()
