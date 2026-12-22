import json, math, numpy as np

ev = json.load(open("/workspace/seismo/data/catalog.json"))
ev.sort(key=lambda e: e["t"])
t = np.array([e["t"] for e in ev], dtype=np.float64) / 1000.0  # seconds
lat = np.array([e["lat"] for e in ev])
lon = np.array([e["lon"] for e in ev])
mag = np.array([e["m"] for e in ev])
dep = np.array([e["d"] for e in ev])

DAY = 86400.0
R = 6371.0


def haversine(lat0, lon0, la, lo):
    la0 = math.radians(lat0)
    lo0 = math.radians(lon0)
    la1 = np.radians(la)
    lo1 = np.radians(lo)
    dlat = la1 - la0
    dlon = lo1 - lo0
    a = np.sin(dlat / 2) ** 2 + math.cos(la0) * np.cos(la1) * np.sin(dlon / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


rows = []
start_idx = np.searchsorted(t, t[0] + 365 * DAY)  # need 1y of history minimum
for i in range(start_idx, len(ev)):
    if mag[i] < 6.0 or dep[i] > 100:
        continue
    # decluster: reject if a M>=5.5 within prior 72h and 150 km
    w0 = np.searchsorted(t, t[i] - 3 * DAY)
    if i - w0 > 0:
        d = haversine(lat[i], lon[i], lat[w0:i], lon[w0:i])
        if np.any((d <= 150) & (mag[w0:i] >= 5.5)):
            continue
    # target window
    j0 = i + 1
    j1 = np.searchsorted(t, t[i] + 3 * DAY, side="right")
    aft = 0
    if j1 > j0:
        d = haversine(lat[i], lon[i], lat[j0:j1], lon[j0:j1])
        aft = int(np.sum((d <= 100) & (mag[j0:j1] >= 5.0)))
    # features from prior events
    p10 = np.searchsorted(t, t[i] - 3650 * DAY)
    p1 = np.searchsorted(t, t[i] - 365 * DAY)
    p30 = np.searchsorted(t, t[i] - 30 * DAY)
    seg = slice(p10, i)
    d10 = haversine(lat[i], lon[i], lat[seg], lon[seg])
    m10 = mag[seg]
    reg10 = int(np.sum((d10 <= 500) & (m10 >= 5.0)))
    reg10_6 = int(np.sum((d10 <= 500) & (m10 >= 6.0)))
    d1 = haversine(lat[i], lon[i], lat[p1:i], lon[p1:i])
    reg1 = int(np.sum((d1 <= 300) & (mag[p1:i] >= 5.0)))
    d30 = haversine(lat[i], lon[i], lat[p30:i], lon[p30:i])
    d30c = int(np.sum((d30 <= 300) & (mag[p30:i] >= 5.0)))
    # nearest M7 in prior 5 years (any distance)
    p5 = np.searchsorted(t, t[i] - 1825 * DAY)
    m7 = mag[p5:i] >= 7.0
    if np.any(m7):
        d7 = haversine(lat[i], lon[i], lat[p5:i][m7], lon[p5:i][m7])
        big7_km = float(np.min(d7))
    else:
        big7_km = 5000.0
    # last M6 within 200km, hours
    m6 = mag[p10:i] >= 6.0
    since6 = 24 * 3650.0
    if np.any(m6):
        d6 = haversine(lat[i], lon[i], lat[p10:i][m6], lon[p10:i][m6])
        ok = d6 <= 200
        if np.any(ok):
            idx = np.where(m6)[0][ok]
            since6 = (t[i] - t[p10:i][idx][-1]) / 3600.0
    rows.append({
        "id": ev[i]["id"], "t": t[i], "lat": lat[i], "lon": lon[i], "mag": mag[i],
        "depth": dep[i], "place": ev[i]["p"], "aft": aft,
        "f": [
            mag[i],
            math.log10(dep[i] + 1),
            math.log10(1 + reg10),
            math.log10(1 + reg1),
            math.log10(1 + d30c),
            math.log10(1 + min(big7_km, 2000)),
            math.log10(1 + max(0.0, (t[i] - t[p5:i][m7][-1]) / DAY)) if np.any(m7) else math.log10(1826),
            math.log10(1 + min(since6, 87600)),
            abs(lat[i]) / 90.0,
            math.log10((reg10 + 1) / (reg10_6 + 1)),
        ],
    })

print("mainshocks", len(rows))
print("positive rate", sum(1 for r in rows if r["aft"] > 0) / len(rows))
json.dump(rows, open("/workspace/seismo/data/mainshocks.json", "w"))
