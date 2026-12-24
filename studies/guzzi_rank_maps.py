"""Engine maps for guzzi_rank_improvements.py: the Keihin engine at five mixture
trims, four combustion phasings, four valve timings, and two alternative gas
models (30% more wall heat; freer breathing). Jetting is calibrated once and
held. Slow (about 20 minutes on 4 cores). Writes out/rank_maps.pkl."""
import sys, os, pickle
from concurrent.futures import ProcessPoolExecutor
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "studies"))
from guzzi_real_world import load, build, shared_cooling
from bsfcmodel import Vehicle, load_yaml
from bsfcmodel.cv import make_engine
from bsfcmodel.analysis import sync_ambient
from bsfcmodel.cycle import FuelMap

TRIMS = (0.88, 1.0, 1.1, 1.2, 1.32)
VARIANTS = {"base": {}, "ca15": dict(ca50=15.0), "ca22": dict(ca50=22.0), "ca30": dict(ca50=30.0),
            "ic35": dict(valves=dict(ic_abdc=35)), "ic65": dict(valves=dict(ic_abdc=65)),
            "ovl": dict(valves=dict(io_btdc=8, ec_atdc=5)), "eo43": dict(valves=dict(eo_bbdc=43)),
            "cht": dict(cal=dict(cht=1.3)), "cd": dict(cal=dict(cd_scale=1.6))}
JETS = ("main_scale", "needle_ann_ref_mm2", "kappa_pilot")


def job(a):
    name, trim, jets, ua0, frac = a
    x = VARIANTS[name]; d = load("guzzi_v35_cvk30.yaml")
    d["combustion"].pop("spark", None)            # phasing is set per map here; the study applies the spark curve
    d["valves"].update(x.get("valves", {}))
    if "ca50" in x: d["combustion"]["ca50_atdc"] = x["ca50"]
    e = make_engine(d); v = Vehicle(load_yaml(os.path.join(ROOT, "engines/bike_guzzi_v35.yaml")))
    sync_ambient(e, v)
    for k, y in jets.items(): setattr(e.carb, k, y)
    e.cal.update(x.get("cal", {})); e.carb.trim = trim; e._phi_last = 1.1 * trim; e.s_idle = 0.02
    from bsfcmodel.thermal import Thermal
    th = Thermal(d["cooling"]); th.UA0, th.c["oil_fraction"] = ua0, frac
    th.apply(e, th.c["reading"]["metal_C"])
    fm = FuelMap(e); fm.add_idle_sweep(e)
    return name, trim, fm


if __name__ == "__main__":
    _, _, th = shared_cooling()
    e, _ = build(load("guzzi_v35_cvk30.yaml"))
    jets = {k: getattr(e.carb, k) for k in JETS}
    out = {"UA0": th.UA0, "jets": jets}
    with ProcessPoolExecutor(4) as ex:
        for n, t, fm in ex.map(job, [(n, t, jets, th.UA0, th.c["oil_fraction"]) for n in VARIANTS for t in TRIMS]):
            out[n, t] = fm; print(n, t, flush=True)
    os.makedirs(os.path.join(ROOT, "out"), exist_ok=True)
    with open(os.path.join(ROOT, "out", "rank_maps.pkl"), "wb") as f:
        pickle.dump(out, f)
