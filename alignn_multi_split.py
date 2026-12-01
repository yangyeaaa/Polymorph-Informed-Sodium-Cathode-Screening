"""
alignn_multi_split.py
=====================
ALIGNN benchmark on the SAME fold assignments as run_multi_split_benchmark.py
(SPLIT_SEEDS defined on the 365-row cleaned table), several model seeds, and
leak-free early stopping on an internal validation subset of each training fold.

Derived from alignn_baseline.py (same graph construction, same reduced architecture,
same optimiser / loss / patience). Differences:
  * folds come from KFold(random_state=split_seed) on the 365 rows, restricted to the
    356 structures with <= N_MAX_ATOMS, so every model sees identical test folds;
  * early stopping uses INTERNAL_VAL_FRAC of the training fold, never the test fold;
  * GPU is used when available; HIDDEN defaults to 128 as stated in the paper
    (alignn_baseline.py had silently trimmed it to 96 for the CPU run - fix the
    Methods text or set HIDDEN = 96 here, but do not leave them inconsistent);
  * out-of-fold predictions are appended to mp_baseline/multisplit/oof_predictions.csv
    with model="alignn", so run_multi_split_benchmark.summarize() covers all four models.

Run (project root, mlip env with alignn + dgl):
    python alignn_multi_split.py
then
    python -c "import run_multi_split_benchmark as r; r.summarize()"
"""
import json, os, sys, time, warnings, pickle
from pathlib import Path
import numpy as np, pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "paches"))
import utils  # noqa: E402

# ----------------------------- CONFIG -----------------------------
SPLIT_SEEDS = [0, 1, 2, 3, 4]
MODEL_SEEDS = [42, 43, 44]
INTERNAL_VAL_FRAC = 0.15
N_SPLITS = 5
TARGETS = ["average_voltage", "capacity_grav", "max_delta_volume"]
STRUCTS = ROOT / "mp_baseline" / "na_structures.pkl"
ELECTRODES = ROOT / "mp_baseline" / "na_electrodes.csv"
OUT_DIR = ROOT / "mp_baseline" / "multisplit"
ALIGNN_LAYERS, GCN_LAYERS, HIDDEN = 2, 2, 128
N_MAX_ATOMS, CUTOFF, MAX_NBR = 100, 8.0, 12
BATCH_SIZE, EPOCHS, PATIENCE = 8, 120, 30
LR, WEIGHT_DECAY = 1e-3, 1e-4
# ------------------------------------------------------------------
OUT_DIR.mkdir(parents=True, exist_ok=True)
OOF_FILE = OUT_DIR / "oof_predictions.csv"
log = utils.log


def pmg_to_jarvis(structure):
    from jarvis.core.atoms import Atoms as JAtoms
    return JAtoms(lattice_mat=np.array(structure.lattice.matrix), coords=np.array(structure.frac_coords),
                  elements=[str(sp.symbol) for sp in structure.species], cartesian=False)


def main():
    import torch, dgl
    from torch.utils.data import DataLoader, Dataset
    from sklearn.model_selection import KFold, train_test_split
    from sklearn.preprocessing import StandardScaler
    from alignn.graphs import Graph
    from alignn.models.alignn import ALIGNN, ALIGNNConfig

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"device: {device}")
    df = utils.load_and_filter(ELECTRODES)
    structs = pickle.load(open(STRUCTS, "rb"))

    log("building ALIGNN graphs once ...")
    items, pos = [], {}
    for i, row in df.iterrows():
        S = structs.get(row.battery_id)
        if S is None or len(S) > N_MAX_ATOMS:
            continue
        try:
            ja = pmg_to_jarvis(S)
            g, lg = Graph.atom_dgl_multigraph(ja, cutoff=CUTOFF, max_neighbors=MAX_NBR,
                                              atom_features="cgcnn", compute_line_graph=True)
            lat = torch.tensor(np.array(ja.lattice_mat), dtype=torch.float32)
            pos[row.battery_id] = len(items)
            items.append((g, lg, lat, np.array([row[t] for t in TARGETS], dtype=np.float32)))
        except Exception:
            pass
    log(f"graphs: {len(items)} built")
    Y_all = np.stack([it[3] for it in items])

    class DS(Dataset):
        def __init__(self, idx, y_scaled): self.idx, self.y = idx, y_scaled
        def __len__(self): return len(self.idx)
        def __getitem__(self, i):
            g, lg, lat, _ = items[self.idx[i]]; return g, lg, lat, torch.from_numpy(self.y[i])

    def collate(batch):
        gs, lgs, lats, ys = zip(*batch)
        return dgl.batch(gs), dgl.batch(lgs), torch.stack(lats), torch.stack(ys)

    def make_model():
        cfg = ALIGNNConfig(name="alignn", alignn_layers=ALIGNN_LAYERS, gcn_layers=GCN_LAYERS,
                           hidden_features=HIDDEN, embedding_features=HIDDEN, output_features=len(TARGETS))
        return ALIGNN(cfg).to(device)

    def fwd(model, g, lg, lat):
        return model([g.to(device), lg.to(device), lat.to(device)])

    def loader(idx, shuffle, scaler):
        return DataLoader(DS(idx, scaler.transform(Y_all[idx]).astype(np.float32)),
                          batch_size=BATCH_SIZE, shuffle=shuffle, collate_fn=collate)

    done = set()
    if OOF_FILE.exists():
        prev = pd.read_csv(OOF_FILE); prev = prev[prev.model == "alignn"]
        done = set(map(tuple, prev[["split_seed", "model_seed"]].drop_duplicates().values.tolist()))
    t0 = time.time()
    for split_seed in SPLIT_SEEDS:
        folds = list(KFold(n_splits=N_SPLITS, shuffle=True, random_state=split_seed).split(df))
        for mseed in MODEL_SEEDS:
            if (split_seed, mseed) in done:
                continue
            log(f"=== alignn split_seed={split_seed} model_seed={mseed} ===")
            rows = []
            for fold, (tr_idx, te_idx) in enumerate(folds):
                ids_tr = [b for b in df.battery_id.values[tr_idx] if b in pos]
                ids_te = [b for b in df.battery_id.values[te_idx] if b in pos]
                ids_fit, ids_val = train_test_split(ids_tr, test_size=INTERNAL_VAL_FRAC,
                                                    random_state=1000 * split_seed + fold)
                fit, val, te = ([pos[b] for b in ids] for ids in (ids_fit, ids_val, ids_te))
                torch.manual_seed(mseed * 10 + fold); np.random.seed(mseed * 10 + fold)
                scaler = StandardScaler().fit(Y_all[fit])
                dl_fit, dl_val, dl_te = loader(fit, True, scaler), loader(val, False, scaler), loader(te, False, scaler)
                model = make_model()
                opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
                lossf = torch.nn.L1Loss()
                best, best_state, bad = np.inf, None, 0
                for ep in range(EPOCHS):
                    model.train()
                    for g, lg, lat, y in dl_fit:
                        loss = lossf(fwd(model, g, lg, lat), y.to(device))
                        opt.zero_grad(); loss.backward(); opt.step()
                    model.eval(); vl = 0.0
                    with torch.no_grad():
                        for g, lg, lat, y in dl_val:
                            vl += lossf(fwd(model, g, lg, lat).cpu(), y).item() * len(y)
                    vl /= len(val)
                    if vl < best - 1e-6:
                        best, bad = vl, 0
                        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                    else:
                        bad += 1
                        if bad >= PATIENCE:
                            break
                model.load_state_dict(best_state); model.eval()
                preds = []
                with torch.no_grad():
                    for g, lg, lat, _ in dl_te:
                        preds.append(fwd(model, g, lg, lat).cpu().numpy())
                P = scaler.inverse_transform(np.vstack(preds))
                for j, t in enumerate(TARGETS):
                    rows += [dict(model="alignn", split_seed=split_seed, model_seed=mseed, fold=fold, battery_id=b,
                                  target=t, y_true=float(Y_all[pos[b], j]), y_pred=float(P[k, j]), n_epochs=ep + 1)
                             for k, b in enumerate(ids_te)]
                log(f"  fold {fold} done, stopped at epoch {ep} ({(time.time()-t0)/60:.1f} min elapsed)")
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            pd.DataFrame(rows).to_csv(OOF_FILE, mode="a", header=not OOF_FILE.exists(), index=False)
            d = pd.DataFrame(rows)
            for t in TARGETS:
                s = d[d.target == t]
                log(f"  {t:18s} R2 = {1 - np.sum((s.y_true-s.y_pred)**2)/np.sum((s.y_true-s.y_true.mean())**2):.3f}")
    log("ALIGNN multi-split finished. Run run_multi_split_benchmark.summarize() for the combined table.")


if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()
    main()
