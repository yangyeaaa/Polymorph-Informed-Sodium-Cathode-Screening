"""
run_multi_split_benchmark.py
============================
RF + Magpie, MiniRoost and MiniCGCNN on IDENTICAL fold assignments, for several
split seeds x several model seeds, with leak-free early stopping.

Why this exists
---------------
* In the submitted version the four models did not share a protocol: RF and MiniRoost
  used the split random_state=42, MiniCGCNN's six "seeds" (42-47) changed the fold
  split as well as the model init, and ALIGNN used split 42 with three model seeds.
  RF on split 42 gives dV R^2 = 0.232, but on 40 other splits 0.30 +/- 0.03, so the
  "0.23 -> 0.31" gap cannot be attributed to structural information.
* In mini_cgcnn_v2.py / mini_roost_v2.py the held-out CV fold is also the set used
  for early stopping (best checkpoint = lowest loss on the test fold). The paper says
  an internal validation subset was used. This script implements what the paper says:
  each training fold is split into proper-train / internal-val (INTERNAL_VAL_FRAC),
  early stopping looks only at internal-val, and the held-out fold is touched once.

Place this file in the project root (next to paches/ and mp_baseline/) and run:
    python run_multi_split_benchmark.py
Outputs (mp_baseline/multisplit/):
    oof_predictions.csv      long table: model, split_seed, model_seed, battery_id, target, y_true, y_pred
    metrics_per_run.csv      R2 / MAE / MAE_over_sigma per (model, split_seed, model_seed, target)
    summary.json             mean +/- sd over splits (model seeds averaged first), paired diff vs RF
Resumable: finished (model, split, seed) runs are skipped if their rows already exist.
"""
import json, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "paches"))
import utils  # noqa: E402

# ----------------------------- CONFIG -----------------------------
SPLIT_SEEDS = [0, 1, 2, 3, 4]          # fold assignments (shared by all models)
MODEL_SEEDS = [42, 43, 44]             # torch init seeds (deep models only)
MODELS = ["rf", "roost", "cgcnn"]      # subset to run
INTERNAL_VAL_FRAC = 0.15               # fraction of each training fold used for early stopping
N_SPLITS = 5
TARGETS = ["average_voltage", "capacity_grav", "max_delta_volume"]
OUT_DIR = ROOT / "mp_baseline" / "multisplit"
CSV = ROOT / "mp_baseline" / "na_electrodes.csv"
STRUCTS = ROOT / "mp_baseline" / "na_structures.pkl"
# ------------------------------------------------------------------
OUT_DIR.mkdir(parents=True, exist_ok=True)
OOF_FILE = OUT_DIR / "oof_predictions.csv"
log = utils.log


def r2(y, p):
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


# ======================= generic torch training ====================
def train_torch(make_model, unpack, train_loader, intval_loader, scaler, epochs, patience, lr, wd, device, seed):
    """Mirror of train_one_fold in mini_*_v2.py, but early stopping on an INTERNAL validation
    loader and the trained model is returned so the held-out fold is predicted exactly once."""
    import torch
    torch.manual_seed(seed); np.random.seed(seed)
    model = make_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    loss_fn = torch.nn.L1Loss()
    best, best_state, bad = float("inf"), None, 0
    for ep in range(epochs):
        model.train()
        for batch in train_loader:
            inputs, y = unpack(batch, device)
            y_norm = torch.from_numpy(scaler.transform(y.cpu().numpy())).float().to(device)
            loss = loss_fn(model(*inputs), y_norm)
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval(); vl, n = 0.0, 0
        with torch.no_grad():
            for batch in intval_loader:
                inputs, y = unpack(batch, device)
                y_norm = torch.from_numpy(scaler.transform(y.cpu().numpy())).float().to(device)
                vl += loss_fn(model(*inputs), y_norm).item() * len(y); n += len(y)
        vl /= max(n, 1)
        if vl < best - 1e-6:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state); model.eval()
    return model, ep + 1


def predict_torch(model, unpack, loader, scaler, device):
    import torch
    out = []
    with torch.no_grad():
        for batch in loader:
            inputs, _ = unpack(batch, device)
            out.append(scaler.inverse_transform(model(*inputs).cpu().numpy()))
    return np.vstack(out)


# ============================ data =================================
def load_everything():
    df = utils.load_and_filter(CSV)                       # canonical 365-row order
    data = {"df": df}
    if "rf" in MODELS:
        dff, feat = utils.magpie_featurize(df.copy(), n_jobs=1, verbose=True)
        assert len(dff) == len(df), "Magpie featurization dropped rows; align before continuing"
        data["X"] = dff[feat].values.astype(float)
    if "roost" in MODELS:
        import mini_roost_v2 as roost
        ds = roost.NaCathodeDataset(df, TARGETS)
        kept = [i for i, f in enumerate(df.formula_discharge) if roost.parse_composition(f)[0] is not None]
        assert len(kept) == len(ds)
        data["roost"] = (roost, ds, {df.battery_id.iloc[i]: k for k, i in enumerate(kept)})
    if "cgcnn" in MODELS:
        import pickle
        import mini_cgcnn_v2 as cgcnn
        structures = pickle.load(open(STRUCTS, "rb"))
        log("building crystal graphs once for all 365 entries ...")
        ds = cgcnn.CrystalDataset(df, structures, TARGETS)   # entries >N_MAX atoms are skipped inside
        pos = {it["battery_id"]: k for k, it in enumerate(ds.items)}
        log(f"  graphs built: {len(ds)} (skipped {ds._skipped})")
        data["cgcnn"] = (cgcnn, ds, pos)
    return data


# ============================ runners ==============================
def run_rf(data, tr_idx, te_idx):
    from sklearn.ensemble import RandomForestRegressor
    X, df = data["X"], data["df"]
    preds = {}
    for t in TARGETS:
        m = RandomForestRegressor(n_estimators=150, max_depth=20, min_samples_leaf=2, random_state=42, n_jobs=-1)
        m.fit(X[tr_idx], df[t].values[tr_idx]); preds[t] = m.predict(X[te_idx])
    return df.battery_id.values[te_idx], preds


def run_deep(kind, data, tr_idx, te_idx, split_seed, fold, model_seed):
    import torch
    from torch.utils.data import DataLoader, Subset
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    mod, ds, pos = data[kind]
    df = data["df"]
    ids_tr = [b for b in df.battery_id.values[tr_idx] if b in pos]
    ids_te = [b for b in df.battery_id.values[te_idx] if b in pos]
    ids_fit, ids_val = train_test_split(ids_tr, test_size=INTERNAL_VAL_FRAC, random_state=1000 * split_seed + fold)
    sub = lambda ids: Subset(ds, [pos[b] for b in ids])
    scaler = StandardScaler().fit(df.set_index("battery_id").loc[ids_fit, TARGETS].values)
    if kind == "cgcnn":
        unpack = lambda b, dev: ([x.to(dev) for x in b[:4]], b[4])
        make = lambda: mod.MiniCGCNN(n_targets=len(TARGETS))
        bs, epochs, patience, lr, wd = mod.BATCH_SIZE, mod.EPOCHS, mod.PATIENCE, mod.LR, mod.WEIGHT_DECAY
    else:
        unpack = lambda b, dev: ([b[0].to(dev), b[1].to(dev)], b[2])
        make = lambda: mod.MiniRoost(n_targets=len(TARGETS))
        bs, epochs, patience, lr, wd = mod.BATCH_SIZE, mod.EPOCHS, mod.PATIENCE, mod.LR, 1e-4
    dev = mod.DEVICE
    L = lambda ids, shuf: DataLoader(sub(ids), batch_size=bs, shuffle=shuf, num_workers=0)
    model, n_ep = train_torch(make, unpack, L(ids_fit, True), L(ids_val, False), scaler,
                              epochs, patience, lr, wd, dev, seed=model_seed * 10 + fold)
    P = predict_torch(model, unpack, L(ids_te, False), scaler, dev)
    return np.array(ids_te), {t: P[:, j] for j, t in enumerate(TARGETS)}, n_ep


# ============================= main ================================
def main():
    from sklearn.model_selection import KFold
    data = load_everything(); df = data["df"]
    done = set()
    if OOF_FILE.exists():
        prev = pd.read_csv(OOF_FILE)
        done = set(map(tuple, prev[["model", "split_seed", "model_seed"]].drop_duplicates().values.tolist()))
        log(f"resuming: {len(done)} finished runs found")
    t0 = time.time()
    for split_seed in SPLIT_SEEDS:
        folds = list(KFold(n_splits=N_SPLITS, shuffle=True, random_state=split_seed).split(df))
        jobs = [("rf", -1)] if "rf" in MODELS else []
        jobs += [(m, s) for m in MODELS if m != "rf" for s in MODEL_SEEDS]
        for model, mseed in jobs:
            if (model, split_seed, mseed) in done:
                continue
            log(f"=== {model}  split_seed={split_seed}  model_seed={mseed} ===")
            rows = []
            for fold, (tr_idx, te_idx) in enumerate(folds):
                if model == "rf":
                    ids, preds = run_rf(data, tr_idx, te_idx); n_ep = -1
                else:
                    ids, preds, n_ep = run_deep(model, data, tr_idx, te_idx, split_seed, fold, mseed)
                ytrue = df.set_index("battery_id").loc[ids, TARGETS]
                for t in TARGETS:
                    rows += [dict(model=model, split_seed=split_seed, model_seed=mseed, fold=fold, battery_id=b,
                                  target=t, y_true=float(ytrue[t].loc[b]), y_pred=float(p), n_epochs=n_ep)
                             for b, p in zip(ids, preds[t])]
                log(f"  fold {fold} done ({(time.time()-t0)/60:.1f} min elapsed)")
            pd.DataFrame(rows).to_csv(OOF_FILE, mode="a", header=not OOF_FILE.exists(), index=False)
            d = pd.DataFrame(rows)
            for t in TARGETS:
                s = d[d.target == t]; log(f"  {t:18s} R2 = {r2(s.y_true.values, s.y_pred.values):.3f}")
    summarize()


def summarize():
    oof = pd.read_csv(OOF_FILE)
    sig = {t: float(np.std(oof[(oof.model == oof.model.iloc[0]) & (oof.target == t)]
                              .drop_duplicates("battery_id").y_true)) for t in TARGETS}
    # common ids = entries every model predicted (removes the >100-atom entries for a fair pairing)
    common = set.intersection(*[set(oof[oof.model == m].battery_id) for m in oof.model.unique()])
    rows = []
    for (m, ss, ms, t), s in oof.groupby(["model", "split_seed", "model_seed", "target"]):
        sc = s[s.battery_id.isin(common)]
        mae = float(np.mean(np.abs(s.y_true - s.y_pred)))
        rows.append(dict(model=m, split_seed=ss, model_seed=ms, target=t, n=len(s),
                         R2=r2(s.y_true.values, s.y_pred.values), MAE=mae, MAE_over_sigma=mae / sig[t],
                         R2_common=r2(sc.y_true.values, sc.y_pred.values), n_common=len(sc)))
    per = pd.DataFrame(rows); per.to_csv(OUT_DIR / "metrics_per_run.csv", index=False)
    # average model seeds within a split, then mean +/- sd across splits
    bysplit = per.groupby(["model", "target", "split_seed"])[["R2", "R2_common", "MAE_over_sigma"]].mean().reset_index()
    summ = {}
    for (m, t), s in bysplit.groupby(["model", "target"]):
        summ.setdefault(m, {})[t] = {k: {"mean": round(s[k].mean(), 4), "sd": round(s[k].std(ddof=1), 4),
                                         "per_split": [round(v, 4) for v in s[k]]} for k in ["R2", "R2_common", "MAE_over_sigma"]}
    if "rf" in bysplit.model.unique():
        rf = bysplit[bysplit.model == "rf"].set_index(["target", "split_seed"])
        for m in bysplit.model.unique():
            if m == "rf":
                continue
            for t in TARGETS:
                s = bysplit[(bysplit.model == m) & (bysplit.target == t)].set_index("split_seed")
                diff = s.R2_common - rf.loc[t].R2_common.reindex(s.index)
                summ[m][t]["paired_diff_vs_rf_R2_common"] = {"mean": round(diff.mean(), 4), "sd": round(diff.std(ddof=1), 4),
                                                             "wins": int((diff > 0).sum()), "n_splits": int(len(diff))}
    json.dump(summ, open(OUT_DIR / "summary.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()
    main()
