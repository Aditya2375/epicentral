import json, math, datetime

D = "/workspace/seismo/data"
rows = json.load(open(D + "/mainshocks.json"))
model = json.load(open(D + "/model.json"))

SPLIT = 1483228800.0
CAL = 1325376000.0

# magnitude bands from the training years only
bins = []
for lo, hi in [(6.0, 6.5), (6.5, 7.0), (7.0, 7.5), (7.5, 8.0), (8.0, 10.0)]:
    sel = [r for r in rows if r["t"] < CAL and lo <= r["mag"] < hi]
    if sel:
        bins.append({"lo": lo, "hi": hi, "n": len(sel),
                     "rate": round(sum(1 for r in sel if r["aft"] > 0) / len(sel), 3)})
model["bins"] = bins
print("bins", bins)

wanted = [
    ("Turkey", 7.0, "Kahramanmaras, Turkey"),
    ("Japan", 7.0, "Noto Peninsula, Japan"),
    ("Haiti", 7.0, "Haiti"),
    ("Morocco", 6.5, "Marrakesh-Safi, Morocco"),
    ("Myanmar", 7.0, "Sagaing, Myanmar"),
    ("Afghanistan", 6.3, "Herat, Afghanistan"),
    ("Chile", 7.0, "Chile"),
    ("Indonesia", 7.0, "Indonesia"),
]
cases = []
used = set()
for kw, minmag, label in wanted:
    cands = [r for r in rows if r["t"] >= SPLIT and kw.lower() in (r["place"] or "").lower() and r["mag"] >= minmag]
    if not cands:
        continue
    best = max(cands, key=lambda r: r["mag"])
    if best["id"] in used:
        continue
    used.add(best["id"])
    d = datetime.datetime.utcfromtimestamp(best["t"]).strftime("%d %b %Y")
    cases.append({"name": label, "date": d, "mag": round(best["mag"], 1), "p": 0.0,
                  "actual": int(best["aft"]), "id": best["id"]})
print("candidates", [(c["name"], c["mag"], c["actual"]) for c in cases])

# score each case with the exported model, reproducing the JS inference exactly
trees = model["trees"]
lr = model["learning_rate"]
init = model["init_raw"]


def sigmoid(z):
    return 1 / (1 + math.exp(-z))


def raw(x):
    s = init
    for t in trees:
        node = 0
        while t["l"][node] != -1:
            node = t["l"][node] if x[t["f"][node]] <= t["th"][node] else t["r"][node]
        s += lr * t["v"][node]
    return s


iso = model["isotonic"]


def calib(p):
    xs, ys = iso["x"], iso["y"]
    if p <= xs[0]:
        return ys[0]
    if p >= xs[-1]:
        return ys[-1]
    lo = 0
    for i in range(len(xs) - 1):
        if xs[i] <= p <= xs[i + 1]:
            lo = i
            break
    span = (xs[lo + 1] - xs[lo]) or 1
    w = (p - xs[lo]) / span
    return ys[lo] + w * (ys[lo + 1] - ys[lo])


by_id = {r["id"]: r for r in rows}
for c in cases:
    r = by_id[c["id"]]
    c["p"] = round(calib(sigmoid(raw(r["f"]))), 4)
    c["features"] = [round(v, 6) for v in r["f"]]
model["cases"] = cases
print([(c["name"], c["p"], c["actual"]) for c in cases])

json.dump(model, open(D + "/model.json", "w"))
S = "/workspace/seismo/site/data/model.js"
open(S, "w").write("window.AFTERSHOCK_MODEL=" + json.dumps(model, separators=(",", ":")) + ";\n")
print("model.js", len(open(S).read()))
json.dump(cases, open("/workspace/seismo/data/cases_check.json", "w"))
