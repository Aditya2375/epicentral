import json, math, numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.preprocessing import StandardScaler

rows = json.load(open("/workspace/seismo/data/mainshocks.json"))
rows.sort(key=lambda r: r["t"])
X = np.array([r["f"] for r in rows], dtype=np.float64)
y = np.array([1 if r["aft"] > 0 else 0 for r in rows])
cnt = np.array([r["aft"] for r in rows], dtype=np.float64)
tt = np.array([r["t"] for r in rows])

SPLIT = 1483228800.0  # 2017-01-01 UTC
CAL = 1325376000.0    # 2012-01-01 UTC
tr = tt < CAL
cal = (tt >= CAL) & (tt < SPLIT)
te = tt >= SPLIT
print("train", tr.sum(), "test", te.sum(), "test pos rate", y[te].mean())

gb = GradientBoostingClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
                                min_samples_leaf=20, subsample=1.0, random_state=7)
gb.fit(X[tr], y[tr])
from sklearn.isotonic import IsotonicRegression
iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
iso.fit(gb.predict_proba(X[cal])[:, 1], y[cal])
p_raw = gb.predict_proba(X[te])[:, 1]
p = iso.predict(p_raw)

base_rate = y[tr].mean()
mag_only = LogisticRegression().fit(X[tr][:, [0]], y[tr])
p_mag = mag_only.predict_proba(X[te][:, [0]])[:, 1]

def metrics(pv, name):
    return {
        "name": name,
        "auc": round(float(roc_auc_score(y[te], pv)), 4),
        "brier": round(float(brier_score_loss(y[te], pv)), 4),
        "logloss": round(float(-np.mean(y[te] * np.log(np.clip(pv, 1e-6, 1)) + (1 - y[te]) * np.log(np.clip(1 - pv, 1e-6, 1)))), 4),
        "mean_pred": round(float(pv.mean()), 4),
    }

m_model = metrics(p, "Model")
m_base = metrics(np.full(te.sum(), base_rate), "Climatology")
m_mag = metrics(p_mag, "Magnitude only")
print(m_model, m_base, m_mag)

# reliability bins on test
bins = []
for k in range(5):
    lo, hi = k / 5, (k + 1) / 5
    m = (p >= lo) & (p < hi) if k < 4 else (p >= lo)
    if m.sum() > 0:
        bins.append({"lo": lo, "hi": hi, "n": int(m.sum()), "pred": round(float(p[m].mean()), 4),
                     "obs": round(float(y[te][m].mean()), 4)})
print(bins)

# count model
sc = StandardScaler().fit(X[tr])
pr = PoissonRegressor(alpha=1e-3, max_iter=500).fit(sc.transform(X[tr]), cnt[tr])
cnt_pred = pr.predict(sc.transform(X[te]))
mae_model = float(np.mean(np.abs(cnt_pred - cnt[te])))
mae_base = float(np.mean(np.abs(np.full(te.sum(), cnt[tr].mean()) - cnt[te])))
print("count MAE model", round(mae_model, 3), "base", round(mae_base, 3))

# ---- export trees ----
trees = []
for est in gb.estimators_[:, 0]:
    t_ = est.tree_
    trees.append({
        "f": t_.feature.tolist(),
        "th": [round(float(x), 6) for x in t_.threshold.tolist()],
        "l": t_.children_left.tolist(),
        "r": t_.children_right.tolist(),
        "v": [round(float(x), 6) for x in t_.value.ravel().tolist()],
    })

p0 = float(y[tr].mean())
init_raw = math.log(p0 / (1 - p0))
lr = gb.learning_rate

# parity check: JS-side formula in numpy
def raw_score(Xm):
    out = np.full(Xm.shape[0], init_raw)
    for t_ in trees:
        for i in range(Xm.shape[0]):
            node = 0
            while t_["l"][node] != -1:
                node = t_["l"][node] if Xm[i, t_["f"][node]] <= t_["th"][node] else t_["r"][node]
            out[i] += lr * t_["v"][node]
    return out

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

sample = np.where(te)[0][:400]
p_check = sigmoid(raw_score(X[sample]))
print("parity max abs diff vs sklearn:", float(np.max(np.abs(p_check - gb.predict_proba(X[sample])[:, 1]))))
print("uncalibrated test:", metrics(p_raw, "raw"))

model = {
    "features": ["mag", "log_depth", "log_reg10", "log_reg1", "log_30d", "log_d7km", "log_d7days",
                 "log_since6h", "abs_lat", "log_ratio"],
    "init_raw": round(init_raw, 6),
    "learning_rate": lr,
    "trees": trees,
    "count": {"mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(), "coef": pr.coef_.tolist(),
              "intercept": float(pr.intercept_)},
    "metrics": {"model": m_model, "climatology": m_base, "magnitude_only": m_mag,
                "count_mae": round(mae_model, 3), "count_mae_base": round(mae_base, 3),
                "n_train": int(tr.sum()), "n_test": int(te.sum()),
                "test_from": "2017-01-01", "base_rate_train": round(float(p0), 4),
                "test_obs_rate": round(float(y[te].mean()), 4)},
    "reliability": bins,
    "isotonic": {"x": [round(float(v), 6) for v in iso.X_thresholds_.tolist()],
                 "y": [round(float(v), 6) for v in iso.y_thresholds_.tolist()]},
}
json.dump(model, open("/workspace/seismo/data/model.json", "w"))
print("model.json bytes", len(json.dumps(model)))
print("trees", len(trees))
print("iso knots", len(iso.X_thresholds_))
print("calib set", int(cal.sum()), "pos", round(float(y[cal].mean()),3))
