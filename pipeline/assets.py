import json, os, urllib.request, zipfile, io, csv, math

D = "/workspace/seismo/data"

# 1. compact catalog for in-browser feature computation
ev = json.load(open(D + "/catalog.json"))
ev.sort(key=lambda e: e["t"])
T0 = 631152000000.0  # 1990-01-01 UTC ms
lat = [int(round(e["lat"] * 100)) for e in ev]
lon = [int(round(e["lon"] * 100)) for e in ev]
hrs = [int(round((e["t"] - T0) / 3600000.0)) for e in ev]
mg = [int(round(e["m"] * 10)) for e in ev]
dep = [int(round(min(e["d"], 700))) for e in ev]
compact = {"t0": T0, "n": len(ev), "lat": lat, "lon": lon, "h": hrs, "m": mg, "d": dep}
json.dump(compact, open(D + "/catalog.js", "w"), separators=(",", ":"))
print("catalog.js", os.path.getsize(D + "/catalog.js"))

# 2. notable recent quakes for the scenario picker
recent = []
for e in ev:
    if e["m"] >= 6.0 and e["t"] >= 1609459200000.0:  # 2021+
        recent.append({"id": e["id"], "t": e["t"], "lat": round(e["lat"], 2), "lon": round(e["lon"], 2),
                       "m": round(e["m"], 1), "d": e["d"], "p": e["p"]})
recent.sort(key=lambda r: -r["t"])
json.dump(recent, open(D + "/recent.js", "w"), separators=(",", ":"))
print("recent", len(recent), os.path.getsize(D + "/recent.js"))

# 3. cities (GeoNames, CC BY 4.0)
p = D + "/cities15000.zip"
if not os.path.exists(p):
    with urllib.request.urlopen("https://download.geonames.org/export/dump/cities15000.zip", timeout=120) as r:
        open(p, "wb").write(r.read())
z = zipfile.ZipFile(p)
rows = []
with z.open("cities15000.txt") as f:
    for line in io.TextIOWrapper(f, encoding="utf-8"):
        c = line.rstrip("\n").split("\t")
        pop = int(c[14] or 0)
        if pop < 50000:
            continue
        rows.append({"n": c[1], "cc": c[8], "lat": round(float(c[4]), 2), "lon": round(float(c[5]), 2),
                     "p": pop, "a": c[10]})
print("cities", len(rows))
json.dump(rows, open(D + "/cities.js", "w"), separators=(",", ":"))
print("cities.js", os.path.getsize(D + "/cities.js"))

# 4. world land polygons (Natural Earth 110m, public domain)
w = D + "/ne_110m_land.geojson"
if not os.path.exists(w):
    with urllib.request.urlopen("https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_land.geojson", timeout=120) as r:
        open(w, "wb").write(r.read())
g = json.load(open(w))
polys = []
for feat in g["features"]:
    geom = feat["geometry"]
    coords = geom["coordinates"]
    if geom["type"] == "Polygon":
        coords = [coords]
    for poly in coords:
        ring = poly[0]
        polys.append([[round(x, 2), round(y, 2)] for x, y in ring])
json.dump(polys, open(D + "/world.js", "w"), separators=(",", ":"))
print("world polys", len(polys), os.path.getsize(D + "/world.js"))
