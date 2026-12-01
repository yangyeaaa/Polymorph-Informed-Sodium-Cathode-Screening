"""
mp_lookup_candidates.py
=======================
Free DFT cross-check for the candidate pool: looks up every admissible candidate composition (discharged and
redox-limited charged) in the Materials Project *materials* database. A candidate was only removed at generation
time if it already existed as a sodium *insertion-electrode pair*; its discharged or charged composition may
still exist in MP as an ordinary material with a DFT (GGA/GGA+U) energy above hull and, for some, an ICSD tag
(theoretical = False means an experimental structure exists).

Run in the mlip env (needs mp-api; no GPU, a few minutes):
    set MP_API_KEY=...            (do NOT hard-code the key in this file)
    python mp_lookup_candidates.py

Input : candidates_filtered.csv  (same folder as this script, or mp_baseline/)
Output: mp_baseline/mp_lookup_candidates.csv   one row per (candidate, role, MP material)
        mp_baseline/mp_lookup_summary.txt      short human-readable summary
"""
import os, sys, time
from pathlib import Path
import pandas as pd
from pymatgen.core import Composition

ROOT = Path(__file__).resolve().parent
OUTDIR = ROOT / "mp_baseline"; OUTDIR.mkdir(exist_ok=True)
CAND = next((p for p in [ROOT / "candidates_filtered.csv", OUTDIR / "candidates_filtered.csv"] if p.exists()), None)
FIELDS = ["material_id", "formula_pretty", "energy_above_hull", "formation_energy_per_atom", "is_stable",
          "theoretical", "nsites", "volume", "symmetry"]


def get(doc, key):
    v = doc.get(key) if isinstance(doc, dict) else getattr(doc, key, None)
    return v


def search(mpr, formula):
    ep = getattr(getattr(mpr, "materials", mpr), "summary", None) or mpr.summary
    for attempt in range(3):
        try:
            return ep.search(formula=formula, fields=FIELDS)
        except Exception as e:                      # network hiccup / rate limit
            last = e; time.sleep(3 * (attempt + 1))
    print(f"  !! query failed for {formula}: {last}")
    return None


def main():
    key = os.environ.get("MP_API_KEY")
    if not key:
        sys.exit("Set the MP_API_KEY environment variable first (set MP_API_KEY=...).")
    if CAND is None:
        sys.exit("candidates_filtered.csv not found next to this script or in mp_baseline/.")
    from mp_api.client import MPRester
    try:
        mpr = MPRester(key, use_document_model=False)
    except TypeError:
        mpr = MPRester(key)

    cand = pd.read_csv(CAND)
    ccol = "formula_charge_redox_limit" if "formula_charge_redox_limit" in cand.columns else "charged_formula"
    jobs = {}
    for _, r in cand.iterrows():
        for role, f in (("discharged", r["formula_discharge"]), ("charged", r[ccol])):
            if isinstance(f, str) and f.strip():
                red = Composition(f).reduced_formula
                jobs.setdefault(red, []).append((r["formula_discharge"], role))
    print(f"{len(cand)} candidates -> {len(jobs)} distinct reduced formulas to look up")

    rows, failed = [], []
    for i, (red, users) in enumerate(sorted(jobs.items()), 1):
        docs = search(mpr, red)
        if docs is None:
            failed.append(red); continue
        for doc in docs:
            sym = get(doc, "symmetry")
            sg = (sym.get("symbol") if isinstance(sym, dict) else getattr(sym, "symbol", None)) if sym else None
            for cand_formula, role in users:
                rows.append(dict(candidate=cand_formula, role=role, mp_formula=red,
                                 material_id=str(get(doc, "material_id")),
                                 e_above_hull=get(doc, "energy_above_hull"),
                                 formation_energy_per_atom=get(doc, "formation_energy_per_atom"),
                                 is_stable=get(doc, "is_stable"), theoretical=get(doc, "theoretical"),
                                 nsites=get(doc, "nsites"), volume=get(doc, "volume"), spacegroup=sg))
        if i % 25 == 0:
            print(f"  {i}/{len(jobs)} formulas done, {len(rows)} hits so far")

    out = pd.DataFrame(rows)
    out.to_csv(OUTDIR / "mp_lookup_candidates.csv", index=False)
    lines = [f"candidates: {len(cand)}; distinct formulas queried: {len(jobs)}; failed queries: {len(failed)}"]
    if len(out):
        best = out.sort_values("e_above_hull").groupby(["candidate", "role"], as_index=False).first()
        for role in ("discharged", "charged"):
            b = best[best.role == role]
            lines.append(f"{role}: {len(b)} candidates have an MP entry of the same composition; "
                         f"{int((b.e_above_hull <= 0.025).sum())} with E_hull <= 0.025 eV/atom; "
                         f"{int((b.theoretical == False).sum())} with an experimental (ICSD) structure")  # noqa: E712
        lines.append("")
        lines.append(best[best.role == "discharged"].sort_values("e_above_hull")
                     [["candidate", "material_id", "e_above_hull", "theoretical", "spacegroup", "nsites"]].to_string(index=False))
    else:
        lines.append("no candidate composition exists in the MP materials database")
    if failed:
        lines.append("failed formulas (rerun to retry): " + ", ".join(failed))
    (OUTDIR / "mp_lookup_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:4]))
    print(f"\nwritten: {OUTDIR / 'mp_lookup_candidates.csv'} and mp_lookup_summary.txt")


if __name__ == "__main__":
    main()
