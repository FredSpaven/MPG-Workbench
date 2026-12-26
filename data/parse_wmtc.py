import re, sys, csv
src, out = sys.argv[1], sys.argv[2]
L = open(src, encoding="utf-8").read().split("\n")
titles = [(i, L[i+1]) for i, l in enumerate(L) if re.search(r"\*Table Ap6-(\d+)\*", l)]
SETS = {
    "3-2": {"p1": "cycle part 1 for vehicle classes 2-2 and 3", "p2": "cycle part 2 for vehicle classes 2-2 and 3", "p3": "cycle part 3 for vehicle class 3-2"},
    "2-1": {"p1": "cycle part 1, reduced speed for vehicle classes 1 and 2-1", "p2": "cycle part 2, reduced speed for vehicle class 2-1"},
}
want = SETS[sys.argv[3] if len(sys.argv) > 3 else "3-2"]
data = {k: {} for k in want}
for j, (i, t) in enumerate(titles):
    if "stage 2" not in t: continue
    key = next((k for k, s in want.items() if s in t), None)
    if not key: continue
    end = titles[j+1][0] if j+1 < len(titles) else len(L)
    for l in L[i+2:end]:
        m = re.match(r"^\s*(\d+)\s+(\d+(?:,\d+)?)\s*$", l)
        if m: data[key][int(m.group(1))] = float(m.group(2).replace(",", "."))
with open(out, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["part", "t_s", "speed_kmh"])
    for k in want:
        ts = sorted(data[k]); print(k, len(ts), ts[0], ts[-1], max(data[k].values()), sum(data[k].values())/3600, "km")
        for t in ts: w.writerow([k[1], t, data[k][t]])
