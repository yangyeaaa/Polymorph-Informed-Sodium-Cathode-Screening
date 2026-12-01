"""
chgnet_voltage_calibration.py
=============================
Calibrate CHGNet voltages and strains against the Materials Project values on the 365 training pairs,
so the candidate-stage CHGNet numbers come with an error bar (R1: "voltages could be computed directly
with CHGNet"; R1: anisotropic / signed volume change).

For every training pair:
  A. MP-endpoint protocol : relax the MP discharged structure (na_structures.pkl) and the MP charged
     structure (fetched by id_charge) -> voltage and volume change per framework unit. This is the
     quantity MP itself tabulates, so it checks CHGNet's energy scale.
  B. Same-cell protocol   : desodiate the discharged cell to the MP charged Na content (Ewald-ordered),
     relax -> signed dV, per-axis and principal strains, anisotropy, voltage. This is the protocol used
     for the candidates, so A-vs-B on known materials tells how much the same-cell approximation costs.

Output: mp_baseline/chgnet_calibration.csv (+ cache), printed MAE / R^2 of CHGNet vs MP voltage and |dV|,
and the training-set distribution of anisotropy (new SI figure: how often one axis contracts while
another expands).

Needs MP_API_KEY in the environment (do NOT hard-code it in the script).
Usage (two phases, so MP access and CHGNet can live in different conda envs):
    python chgnet_voltage_calibration.py --fetch-only          # any env with mp-api: caches ids + charged structures
    python chgnet_voltage_calibration.py [--limit 30] --device cuda   # CHGNet env: no mp-api needed afterwards
"""
import argparse, json, os, pickle, sys, time, traceback, warnings
from pathlib import Path
import numpy as np, pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "paches"))
import utils                                   # noqa: E402
import chgnet_tools as ct                      # noqa: E402
from pymatgen.core import Composition          # noqa: E402

OUT = ROOT / "mp_baseline" / "chgnet_calibration.csv"
CACHE = ROOT / "mp_baseline" / "chgnet_calibration.cache.json"
IDS_CACHE = ROOT / "mp_baseline" / "battery_endpoint_ids.json"
STRUCT_CACHE = ROOT / "mp_baseline" / "charged_structures_mp.json"   # battery_id -> charged structure (pymatgen dict)
log = utils.log


def fetch_endpoint_ids(battery_ids, df):
    """battery_id -> [id_charge, id_discharge]. The current MP API no longer exposes battery_id, so docs are
    matched to our rows by (formula_charge, formula_discharge, average_voltage, capacity_grav)."""
    if IDS_CACHE.exists():
        d = json.load(open(IDS_CACHE))
        if sum(b in d for b in battery_ids) >= 0.9 * len(battery_ids):
            return d
    from mp_api.client import MPRester
    from pymatgen.core import Composition
    key = os.environ.get("MP_API_KEY")
    if not key:
        sys.exit("set MP_API_KEY in the environment first")
    with MPRester(key, use_document_model=False) as mpr:
        try:
            res = mpr.materials.insertion_electrodes
        except AttributeError:
            res = mpr.insertion_electrodes
        docs = res.search(working_ion="Na")
    get = lambda d, f: d.get(f) if isinstance(d, dict) else getattr(d, f, None)
    if docs:
        d0 = docs[0]
        log("doc keys: " + ", ".join(sorted(d0.keys()) if isinstance(d0, dict) else []))
        log(f"doc example: id_charge={get(d0,'id_charge')} id_discharge={get(d0,'id_discharge')} "
            f"{get(d0,'formula_charge')} -> {get(d0,'formula_discharge')} V={get(d0,'average_voltage')}")
    red = lambda f: Composition(f).reduced_formula if f else None
    sig = lambda fc, fd, v, c: (red(fc), red(fd), round(float(v), 3), round(float(c), 1))
    by_sig = {}
    for d in docs:
        try:
            by_sig.setdefault(sig(get(d, "formula_charge"), get(d, "formula_discharge"), get(d, "average_voltage"), get(d, "capacity_grav")), []).append(d)
        except Exception:
            continue
    out = {}
    for r in df.itertuples():
        cands = by_sig.get(sig(r.formula_charge, r.formula_discharge, r.average_voltage, r.capacity_grav), [])
        if cands:
            d = cands[0]
            out[r.battery_id] = [get(d, "id_charge"), get(d, "id_discharge")]
    hit = sum(b in out for b in battery_ids)
    log(f"endpoint ids: {hit}/{len(battery_ids)} training pairs matched by formula+voltage+capacity ({len(docs)} Na electrode docs)")
    if hit < len(battery_ids):
        log("  unmatched examples: " + ", ".join([b for b in battery_ids if b not in out][:5]))
    json.dump(out, open(IDS_CACHE, "w"), indent=1)
    return out


def fetch_structure(mpr, mid):
    return mpr.get_structure_by_material_id(mid)


def fetch_all_charged_structures(df, ids):
    """Phase 1 (needs mp-api): download every charged endpoint structure once and cache it as JSON."""
    from mp_api.client import MPRester
    from pymatgen.core import Structure
    cache = json.load(open(STRUCT_CACHE)) if STRUCT_CACHE.exists() else {}
    key = os.environ.get("MP_API_KEY")
    with MPRester(key) as mpr:                                  # default document model: structures come back as Structure objects
        for i, bid in enumerate(df.battery_id):
            if bid in cache:
                continue
            id_c = ids.get(bid, [None, None])[0]
            if not id_c:
                cache[bid] = None; continue
            try:
                cache[bid] = fetch_structure(mpr, id_c).as_dict()
            except Exception as e:
                log(f"  {bid}: could not fetch {id_c} ({e})"); cache[bid] = None
            if i % 20 == 0:
                json.dump(cache, open(STRUCT_CACHE, "w")); log(f"  fetched {i+1}/{len(df)}")
    json.dump(cache, open(STRUCT_CACHE, "w"))
    log(f"charged structures cached: {sum(v is not None for v in cache.values())} of {len(df)} -> {STRUCT_CACHE}")
    return cache


def framework_units(struct):
    """Number of non-Na atoms in the cell (framework size proxy for scaling between cells)."""
    return sum(1 for s in struct if s.specie.symbol != "Na")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fmax", type=float, default=0.05)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--max_atoms", type=int, default=160)
    ap.add_argument("--fetch-only", action="store_true", help="phase 1: only download MP endpoint ids + charged structures (needs mp-api)")
    args = ap.parse_args()

    df = utils.load_and_filter(ROOT / "mp_baseline" / "na_electrodes.csv")
    if args.limit:
        df = df.head(args.limit)
    structs = pickle.load(open(ROOT / "mp_baseline" / "na_structures.pkl", "rb"))
    ids = fetch_endpoint_ids(list(df.battery_id), df)
    if args.fetch_only:
        fetch_all_charged_structures(df, ids); return
    from pymatgen.core import Structure
    charged_cache = json.load(open(STRUCT_CACHE)) if STRUCT_CACHE.exists() else {}
    if not charged_cache:
        log("no charged-structure cache found -> fetching from MP now (requires mp-api in this env)")
        charged_cache = fetch_all_charged_structures(df, ids)
    calc, dev = ct.get_calculator(args.device)
    cache = json.load(open(CACHE)) if CACHE.exists() else {}
    e_na = cache.get("__E_Na__") or ct.na_reference_energy(calc)
    cache["__E_Na__"] = e_na
    log(f"CHGNet on {dev}; E(Na) = {e_na:.4f} eV/atom; {len(df)} pairs")

    rows, t0 = [], time.time()
    for i, r in df.iterrows():
        bid = r.battery_id
        rec = dict(battery_id=bid, formula_discharge=r.formula_discharge, formula_charge=r.formula_charge,
                   mp_voltage=r.average_voltage, mp_max_delta_volume=r.max_delta_volume)
        if bid in cache:
            rows.append({**rec, **cache[bid]}); continue
        try:
            Sd = ct.clean_structure(structs[bid])
            if len(Sd) > args.max_atoms:
                rec["status"] = f"cell_too_large({len(Sd)})"; rows.append(rec); continue
            Sd_r, Ed, _, cd = ct.relax(Sd, calc, args.fmax, args.steps)
            out = dict(status="ok", n_atoms=len(Sd), E_discharged=Ed, converged_d=cd)
            na_d = sum(1 for s in Sd if s.specie.symbol == "Na")
            # ---- A: MP charged endpoint ----
            if charged_cache.get(bid):
                Sc = ct.clean_structure(Structure.from_dict(charged_cache[bid]))
                if len(Sc) <= args.max_atoms:
                    Sc_r, Ec, _, cc = ct.relax(Sc, calc, args.fmax, args.steps)
                    s = framework_units(Sd_r) / framework_units(Sc_r)       # scale charged cell to discharged framework
                    na_c = sum(1 for x in Sc if x.specie.symbol == "Na") * s
                    n = na_d - na_c
                    out.update(A_voltage=ct.average_voltage(Ed, Ec * s, n, e_na) if n > 0 else np.nan,
                               A_abs_dV=abs(Sc_r.volume * s - Sd_r.volume) / Sd_r.volume,
                               A_signed_dV=(Sc_r.volume * s - Sd_r.volume) / Sd_r.volume, A_converged=cc, A_n_na=n)
            # ---- B: same-cell desodiation to the MP charged Na content ----
            comp_c, comp_d = Composition(r.formula_charge), Composition(r.formula_discharge)
            fw_d = sum(v for k, v in comp_d.get_el_amt_dict().items() if k != "Na")
            fw_c = sum(v for k, v in comp_c.get_el_amt_dict().items() if k != "Na")
            frac = 1.0 - (comp_c["Na"] * fw_d / fw_c) / comp_d["Na"] if comp_d["Na"] > 0 else 1.0
            Sb, n_rm, how = ct.desodiate(Sd, frac, seed=i)
            Sb_r, Eb, _, cb = ct.relax(Sb, calc, args.fmax, args.steps)
            st = ct.lattice_strain(Sd_r, Sb_r)
            out.update(B_frac_removed=frac, B_n_removed=n_rm, B_method=how, B_converged=cb,
                       B_voltage=ct.average_voltage(Ed, Eb, n_rm, e_na),
                       **{f"B_{k}": v for k, v in st.items()})
            cache[bid] = out
            json.dump(cache, open(CACHE, "w"))
            rows.append({**rec, **out})
            log(f"[{i+1}/{len(df)}] {r.formula_discharge:20s} MP V={r.average_voltage:.2f}  "
                f"A V={out.get('A_voltage', np.nan):.2f}  B V={out['B_voltage']:.2f}  "
                f"MP|dV|={r.max_delta_volume:.3f} B dV={st['signed_dV']:+.3f} aniso={st['anisotropy']:.3f}  "
                f"({(time.time()-t0)/60:.1f} min)")
        except Exception as e:
            rec.update(status=f"fail:{type(e).__name__}", error=traceback.format_exc()[-300:]); rows.append(rec)
            log(f"    FAILED {bid}: {e}")
        pd.DataFrame(rows).to_csv(OUT, index=False)

    d = pd.DataFrame(rows); d = d[d.status == "ok"]
    def r2(y, p):
        m = np.isfinite(y) & np.isfinite(p); y, p = y[m], p[m]
        return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2), np.mean(np.abs(y - p)), int(m.sum())
    for lab, col in [("A (MP endpoints)", "A_voltage"), ("B (same cell)", "B_voltage")]:
        if col in d:
            R, mae, n = r2(d.mp_voltage.values, d[col].values)
            log(f"voltage {lab:18s}: R2={R:.3f}  MAE={mae:.3f} V  n={n}")
    for lab, col in [("A", "A_abs_dV"), ("B", "B_abs_dV")]:
        if col in d:
            R, mae, n = r2(d.mp_max_delta_volume.values, d[col].values)
            log(f"|dV|   {lab:18s}: R2={R:.3f}  MAE={mae:.4f}  n={n}")
    if "B_anisotropy" in d:
        opp = ((d.B_principal_min < -0.01) & (d.B_principal_max > 0.01)).mean()
        log(f"anisotropy: median {d.B_anisotropy.median():.3f}; {100*opp:.0f}% of pairs have one axis contracting "
            f"and another expanding by >1%")


if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()
    main()
