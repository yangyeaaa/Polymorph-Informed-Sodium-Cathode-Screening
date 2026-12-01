"""
chgnet_tools.py
===============
Shared helpers for the CHGNet stage of the revised pipeline:

  * get_calculator()                 CHGNet ASE calculator (GPU if available, NVML bypass as before)
  * relax()                          FrechetCellFilter + FIRE, returns relaxed structure, energy, steps, converged
  * lattice_strain()                 signed volume change, per-axis strain and principal strains between two cells
  * redox_limited_na_removal()       how many Na per formula unit can leave before a TM exceeds its highest
                                     allowed oxidation state (the "degree of desodiation" R2 asked for)
  * desodiate()                      remove a given number of Na atoms from a cell, Ewald-ordered when possible
  * na_reference_energy()            CHGNet energy of bcc Na per atom (voltage reference)
  * average_voltage()                V = -[E(Na_x H) - E(Na_y H) - (x-y) E_Na] / ((x-y) e)

Everything here is pure pymatgen/ASE apart from get_calculator(), so the structure logic can be
unit-tested without CHGNet (see smoke_test() at the bottom: it uses a Lennard-Jones calculator).
"""
from __future__ import annotations
import math
import numpy as np
from pymatgen.core import Composition, Element, Structure


def _patch_pymatgen_int64():
    """Windows + NumPy 1.x: pymatgen passes `pbc` as C long (int32) to the Cython neighbour finder that
    expects int64 ("Buffer dtype mismatch, expected 'const int64_t' but got 'long'"). This breaks Ewald
    ordering and CHGNet's own graph construction. Wrap the function so integer arrays are cast to int64."""
    try:
        import pymatgen.optimization.neighbors as _nb
        import pymatgen.core.lattice as _lat
        import pymatgen.core.structure as _st
        orig = _nb.find_points_in_spheres
        if getattr(orig, "_int64_patched", False):
            return

        def wrapped(*args, **kw):
            args = list(args)
            if len(args) > 3:
                args[3] = np.ascontiguousarray(args[3], dtype=np.int64)
            if "pbc" in kw:
                kw["pbc"] = np.ascontiguousarray(kw["pbc"], dtype=np.int64)
            return orig(*args, **kw)
        wrapped._int64_patched = True
        for mod in (_nb, _lat, _st):
            if hasattr(mod, "find_points_in_spheres"):
                mod.find_points_in_spheres = wrapped
    except Exception:
        pass


_patch_pymatgen_int64()

TM = ["Mn", "V", "Fe", "Ni", "Cr", "Cu", "Co", "Ti"]
# Oxidation states a TM may take in the DISCHARGED cathode and the HIGHEST state it may reach on charge.
# Edit here if you disagree (e.g. allow Cu 3+ or Ni 4+); the paper must state whatever is used.
ALLOWED_OX = {"Fe": (2, 3), "Mn": (2, 3, 4), "Co": (2, 3), "Ni": (2, 3), "Cu": (1, 2),
              "V": (3, 4, 5), "Cr": (3, 4), "Ti": (3, 4)}                     # polyanionic / sulfide / fluoride frameworks
# Layered and other simple oxides reach the tetravalent state of Co, Ni and Fe (NaCoO2, NaNiO2, NaFeO2 all cycle on
# the 3+/4+ couple), whereas the inductive effect of polyanions pushes those couples beyond the electrolyte window.
ALLOWED_OX_OXIDE = {**ALLOWED_OX, "Co": (2, 3, 4), "Ni": (2, 3, 4), "Fe": (2, 3, 4)}


def chem_class(formula: str) -> str:
    els = {e.symbol for e in Composition(formula).elements}
    if els & {"P", "S", "Si", "B", "As"} and "O" in els:
        return "polyanionic"
    if "O" in els and len(els) == 3:
        return "oxide"
    return "other"


def allowed_for(formula: str) -> dict:
    return ALLOWED_OX_OXIDE if chem_class(formula) == "oxide" else ALLOWED_OX
FRAMEWORK_OX = {"Na": 1, "O": -2, "P": 5, "F": -1, "Si": 4, "As": 5, "B": 3}   # fixed framework states
FRAMEWORK_OX_OPTIONS = {k: [v] for k, v in FRAMEWORK_OX.items()}
FRAMEWORK_OX_OPTIONS["S"] = [-2, 6]                                              # sulfide or sulfate


# ------------------------------------------------------------------ calculator
def get_calculator(device: str = "cuda"):
    import torch
    import chgnet.utils.common_utils as _cu
    _cu.cuda_devices_sorted_by_free_mem = lambda: [0]          # NVML bypass (as in mlip_validate.py)
    from chgnet.model.dynamics import CHGNetCalculator
    dev = "cuda" if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    calc = CHGNetCalculator(use_device=dev)
    # Windows: chgnet's compiled graph builder (cygraph.pyx) expects C `long` (32-bit) index arrays and fails with
    # "Buffer dtype mismatch, expected 'const long' but got 'long long'". Switch to the pure-Python converter
    # ("legacy"), which produces identical graphs, just a little slower to build.
    try:
        from chgnet.graph import CrystalGraphConverter
        gc = calc.model.graph_converter
        calc.model.graph_converter = CrystalGraphConverter(
            atom_graph_cutoff=gc.atom_graph_cutoff, bond_graph_cutoff=gc.bond_graph_cutoff, algorithm="legacy", verbose=False)
    except Exception as e:                                       # older/newer chgnet without these attributes
        print(f"[chgnet_tools] could not switch graph converter to legacy ({e}); keeping default")
    return calc, dev


def clean_structure(struct: Structure) -> Structure:
    s = struct.copy()
    try:
        s.remove_oxidation_states()
    except Exception:
        pass
    for p in list(s.site_properties):
        try:
            s.remove_site_property(p)
        except Exception:
            pass
    return s


def relax(struct: Structure, calc, fmax: float = 0.05, steps: int = 400):
    """Relax cell + positions. Returns (relaxed_structure, energy_eV, n_steps, converged)."""
    from ase.optimize import FIRE
    from pymatgen.io.ase import AseAtomsAdaptor
    try:
        from ase.filters import FrechetCellFilter as FILT
    except Exception:                                            # old ase
        from ase.constraints import ExpCellFilter as FILT
    atoms = AseAtomsAdaptor.get_atoms(clean_structure(struct))
    atoms.calc = calc
    dyn = FIRE(FILT(atoms), logfile=None)
    converged = bool(dyn.run(fmax=fmax, steps=steps))
    e = float(atoms.get_potential_energy())
    return AseAtomsAdaptor.get_structure(atoms), e, int(dyn.nsteps), converged


# ------------------------------------------------------------------ strain
def lattice_strain(ref: Structure, new: Structure) -> dict:
    """Strain of `new` relative to `ref` (both must be the same cell setting, e.g. discharged -> charged).

    signed_dV   : (V_new - V_ref) / V_ref  (negative = contraction on charge)
    eps_a/b/c   : (l_new - l_ref) / l_ref for the three lattice lengths (cell-setting dependent)
    principal   : eigenvalues of the Green-Lagrange strain tensor E = (F^T F - I)/2 with
                  F = L_new^T (L_ref^T)^-1 ; rotation-invariant, so independent of how ASE re-oriented the cell
    anisotropy  : max(principal) - min(principal)  (0 for an isotropic change)
    max_abs_principal : largest |principal strain| - the "one axis shrinks while another expands" diagnostic
    """
    Lr, Ln = np.array(ref.lattice.matrix), np.array(new.lattice.matrix)
    F = np.linalg.solve(Lr, Ln).T                      # F maps row-vector lattice: Ln = Lr @ F^T
    E = 0.5 * (F.T @ F - np.eye(3))
    princ = np.sort(np.linalg.eigvalsh(E))
    lr, ln = ref.lattice.abc, new.lattice.abc
    return dict(signed_dV=(new.volume - ref.volume) / ref.volume,
                abs_dV=abs(new.volume - ref.volume) / ref.volume,
                eps_a=(ln[0] - lr[0]) / lr[0], eps_b=(ln[1] - lr[1]) / lr[1], eps_c=(ln[2] - lr[2]) / lr[2],
                principal_min=float(princ[0]), principal_mid=float(princ[1]), principal_max=float(princ[2]),
                anisotropy=float(princ[2] - princ[0]), max_abs_principal=float(np.max(np.abs(princ))))


# ------------------------------------------------------------------ redox bookkeeping
def tm_oxidation_states(formula: str, allowed: dict = None):
    """Return {TM: ox} for the discharged composition using pymatgen's oxi_state_guesses, keeping the first
    guess whose TM states are all in `allowed` (default: class-dependent table via allowed_for()).
    None if no admissible guess exists (candidate rejected)."""
    allowed = allowed or allowed_for(formula)
    comp = Composition(formula)
    tms = [e.symbol for e in comp.elements if e.symbol in TM]
    # framework elements are pinned to their fixed states and TMs to the allowed list, so a guess such as
    # "V3+ with P4+" (which pymatgen otherwise proposes) can never slip through
    override = {**FRAMEWORK_OX_OPTIONS, **{t: list(allowed[t]) for t in tms if t in allowed}}
    if any(e.symbol not in override for e in comp.elements):
        return None                                   # element outside the framework/TM vocabulary
    try:
        guesses = comp.oxi_state_guesses(max_sites=-1, oxi_states_override=override)
    except Exception:
        guesses = ()
    for g in guesses:
        ox = {t: g[t] for t in tms}
        if all(float(ox[t]).is_integer() and int(ox[t]) in allowed.get(t, ()) for t in tms):
            return {t: int(v) for t, v in ox.items()}
    # fallback: charge balance with fixed framework states, single TM only, integer states only
    if len(tms) == 1 and all(e.symbol in FRAMEWORK_OX or e.symbol in TM for e in comp.elements):
        q = sum(FRAMEWORK_OX[e.symbol] * comp[e] for e in comp.elements if e.symbol in FRAMEWORK_OX)
        ox = -q / comp[tms[0]]
        if float(ox).is_integer() and int(ox) in allowed.get(tms[0], ()):
            return {tms[0]: int(ox)}
    return None


def redox_limited_na_removal(formula: str, allowed: dict = None):
    """Na per formula unit that can be removed before any TM exceeds max(allowed); `allowed` defaults to the
    class-dependent table (allowed_for). Returns a dict or None if the discharged state is not admissible."""
    allowed = allowed or allowed_for(formula)
    comp = Composition(formula)
    ox = tm_oxidation_states(formula, allowed)
    if ox is None:
        return None
    n_na = comp["Na"]
    budget = sum(comp[t] * (max(allowed[t]) - ox[t]) for t in ox)   # electrons the TM sublattice can give up
    n_rem = min(n_na, budget)
    # states after removing n_rem Na, assuming the TMs oxidise in order of lowest current state first
    return dict(n_removable=float(n_rem), n_na=float(n_na), frac_removable=float(n_rem / n_na) if n_na else 0.0,
                ox_discharged=ox, electron_budget=float(budget))


# ------------------------------------------------------------------ desodiation
def desodiate(struct: Structure, frac_remove: float, seed: int = 0, method: str = "ewald"):
    """Remove round(frac_remove * n_Na) Na atoms from the cell.

    method="ewald": set the Na sublattice to partial occupancy and take the lowest-Ewald-energy ordering
    (pymatgen OrderDisorderedStructureTransformation); falls back to random removal if oxidation states
    cannot be assigned or the enumeration fails. method="random": seeded random removal.
    Returns (charged_structure, n_removed, method_used)."""
    s = clean_structure(struct)
    na_idx = [i for i, site in enumerate(s) if site.specie.symbol == "Na"]
    n_rm = int(round(frac_remove * len(na_idx)))
    if n_rm <= 0:
        return s.copy(), 0, "none"
    if n_rm >= len(na_idx):
        c = s.copy(); c.remove_species(["Na"]); return c, len(na_idx), "all"
    if method == "ewald":
        try:
            from pymatgen.transformations.standard_transformations import OrderDisorderedStructureTransformation
            occ = 1.0 - n_rm / len(na_idx)
            p = s.copy()
            p.add_oxidation_state_by_guess()
            for i in na_idx:
                p.replace(i, {"Na+": occ})
            t = OrderDisorderedStructureTransformation(algo=0, no_oxi_states=False)   # algo 0 = ALGO_FAST
            ordered = t.apply_transformation(p)
            ordered.remove_oxidation_states()
            if abs(len([x for x in ordered if x.specie.symbol == "Na"]) - (len(na_idx) - n_rm)) <= 1:
                return ordered, n_rm, "ewald"
        except Exception:
            pass
    rng = np.random.default_rng(seed)
    drop = rng.choice(na_idx, n_rm, replace=False)
    c = s.copy(); c.remove_sites(sorted(drop))
    return c, n_rm, "random"


# ------------------------------------------------------------------ voltage
def na_reference_energy(calc, fmax=0.02):
    """CHGNet energy per atom of relaxed bcc Na (a0 = 4.29 A)."""
    bcc = Structure(np.eye(3) * 4.29, ["Na", "Na"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    r, e, _, _ = relax(bcc, calc, fmax=fmax, steps=200)
    return e / len(r)


def average_voltage(e_discharged: float, e_charged: float, n_na_removed: int, e_na: float) -> float:
    """Average intercalation voltage (V vs Na/Na+) between two endpoints of the SAME host cell."""
    if n_na_removed <= 0:
        return float("nan")
    return -(e_discharged - e_charged - n_na_removed * e_na) / n_na_removed


# ------------------------------------------------------------------ smoke test (no CHGNet needed)
def smoke_test():
    from ase.calculators.lj import LennardJones
    calc = LennardJones(sigma=2.5, epsilon=0.05, rc=6.0)
    S = Structure.from_spacegroup("Pnma", np.diag([10.4, 6.1, 4.9]), ["Na", "Fe", "P", "O", "O", "O"],
                                  [[0.28, 0.25, 0.97], [0.0, 0.0, 0.5], [0.09, 0.25, 0.42],
                                   [0.10, 0.25, 0.74], [0.45, 0.25, 0.21], [0.17, 0.05, 0.28]])
    print("test cell:", S.composition.reduced_formula, len(S), "atoms")
    print("ox states:", tm_oxidation_states("NaFePO4"), "| redox limit:", redox_limited_na_removal("NaFePO4"))
    print("reject Fe4+ candidate NaFePO5 ->", redox_limited_na_removal("NaFePO5"))
    print("NaNiP2O7 (Ni3+ discharged) ->", redox_limited_na_removal("NaNiP2O7"))
    c, n, how = desodiate(S, 0.5, seed=1)
    print(f"desodiate 50%: removed {n} Na via {how}, charged formula {c.composition.reduced_formula}")
    rd, ed, _, _ = relax(S, calc, fmax=0.5, steps=20)
    rc, ec, _, _ = relax(c, calc, fmax=0.5, steps=20)
    print("strain:", {k: round(v, 4) for k, v in lattice_strain(rd, rc).items()})
    print("voltage (LJ, meaningless number, checks the formula):", round(average_voltage(ed, ec, n, -1.0), 3))


if __name__ == "__main__":
    smoke_test()
