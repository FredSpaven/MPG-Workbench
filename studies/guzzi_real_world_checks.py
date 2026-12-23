"""How far the cool-oil and warm-up assumptions move the real-world result.

One change at a time from the phi 1.1 case of guzzi_real_world.py. The carb
calibration and the engine map are not refitted, so only the named change
acts. Ambient cases move the oil, metal and air drag; the engine's own air
density stays at 15 C. Also gives full-throttle power with warm and cool oil.
Writes out/guzzi_real_world_checks.json and prints a table."""
import sys, os, json, copy
from concurrent.futures import ProcessPoolExecutor
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "studies"))
from guzzi_real_world import load, build, shared_cooling, wmtc
from bsfcmodel.cycle import thermal_maps
from bsfcmodel.analysis import sync_ambient

JOBS = {"stock, 3,500 rpm": ("guzzi_v35_vhb26.yaml", 3500),
        "Keihin, 2,500 rpm": ("guzzi_v35_cvk30.yaml", 2500)}


def checks(job):
    name, rpm = job
    e0, v0, th = shared_cooling()
    e, v = (e0, v0) if name == "guzzi_v35_vhb26.yaml" else build(load(name))
    wot = {}
    for oil in (95.0, 58.0):
        e.oil_nu_cSt = th.nu(oil)
        rows = [e.point(n, 1.0, iters=6) for n in range(7000, 9001, 250)]
        pk = max(rows, key=lambda r: r["power"])
        wot[f"{oil:.0f}"] = dict(hp=pk["power"] / 745.7, rpm=pk["rpm"])
    e._phi_last = 1.1
    th.apply(e, th.c["reading"]["metal_C"])
    fm = thermal_maps(e, th)["base"]
    c0, amb0 = copy.deepcopy(th.c), e.t_amb
    rd = c0["reading"]
    out = {"wot": wot, "base": wmtc(e, v, th, fm, rpm)["mpg"]}

    def case(label, amb_C=None, warmup=None, sump_plus=0.0):
        th.c = copy.deepcopy(c0)
        th.c["warmup"].update(warmup or {})
        th.c["oil_fraction"] = (rd["sump_C"] + sump_plus - rd["ambient_C"]) / (rd["metal_C"] - rd["ambient_C"])
        e.t_amb = amb0 if amb_C is None else 273.15 + amb_C
        sync_ambient(e, v)
        out[label] = wmtc(e, v, th, fm, rpm)["mpg"]
        th.c, e.t_amb = c0, amb0
        sync_ambient(e, v)

    case("winter, 5 C air", amb_C=5)
    case("summer, 20 C air", amb_C=20)
    case("bearing oil 15 C hotter than sump", sump_plus=15)
    case("warm-up time constant 5 min", warmup={"tau_min": 5.0})
    case("warm-up time constant 12 min", warmup={"tau_min": 12.0})
    case("oil film never below 40 C", warmup={"film_min_C": 40.0})
    case("no choke", warmup={"choke_min": 0.0})
    case("choke 6 min", warmup={"choke_min": 6.0})
    case("trip 10 km", warmup={"trip_km": 10.0})
    case("trip 80 km", warmup={"trip_km": 80.0})
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as ex:
        res = dict(zip(JOBS, ex.map(checks, JOBS.values())))
    os.makedirs(os.path.join(ROOT, "out"), exist_ok=True)
    with open(os.path.join(ROOT, "out", "guzzi_real_world_checks.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    a, b = res.values()
    print("WMTC mpg, phi 1.1".ljust(36) + "".join(f"{n:>20s}" for n in res))
    for k in a:
        if k != "wot":
            print(f"{k:36s}{a[k]:20.1f}{b[k]:20.1f}")
    for oil in ("95", "58"):
        print(f"{'Peak power, oil ' + oil + ' C, hp':36s}{a['wot'][oil]['hp']:20.1f}{b['wot'][oil]['hp']:20.1f}")
