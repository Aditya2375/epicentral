import json, os, urllib.request, time

BASE = "https://earthquake.usgs.gov/fdsnws/event/1/query"
os.makedirs("/workspace/seismo/data", exist_ok=True)

windows = [
    ("1990-01-01", "2000-01-01", "a"),
    ("2000-01-01", "2009-01-01", "b"),
    ("2009-01-01", "2017-01-01", "c"),
    ("2017-01-01", "2026-12-22", "d"),
]

events = []
for start, end, tag in windows:
    url = (BASE + "?format=geojson&starttime=" + start + "&endtime=" + end +
           "&minmagnitude=5.0&orderby=time-asc&limit=20000")
    path = "/workspace/seismo/data/cat_" + tag + ".json"
    if not os.path.exists(path):
        with urllib.request.urlopen(url, timeout=180) as r:
            data = r.read()
        open(path, "wb").write(data)
        time.sleep(1)
    d = json.load(open(path))
    print(tag, len(d["features"]))
    for f in d["features"]:
        p = f["properties"]
        c = f["geometry"]["coordinates"]
        events.append({
            "t": p["time"],
            "lon": round(c[0], 3),
            "lat": round(c[1], 3),
            "d": round(c[2], 1) if c[2] is not None else 10.0,
            "m": p["mag"],
            "p": (p.get("place") or "")[:80],
            "ty": p.get("type"),
            "id": f["id"],
        })

print("total raw", len(events))
events = [e for e in events if e["ty"] == "earthquake" and e["m"] is not None]
events.sort(key=lambda e: e["t"])
print("earthquakes", len(events))
json.dump(events, open("/workspace/seismo/data/catalog.json", "w"))
print("first", events[0]["t"], "last", events[-1]["t"])
