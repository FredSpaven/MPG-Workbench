"""Snap-throttle wall-film check (X-tau model, Aquino 1981, SAE 810494).
Engine speed is held over the first instants of a snap opening; air steps to
its new value at once, metered fuel steps too, but a fraction X of metered
fuel lands on the manifold walls and leaves with time constant tau. With
no accelerator pump the first cycles after the snap are lean by
    phi_min = phi_new * (1 - X * (1 - m_f_old / m_f_new))
X is unknown for this engine; a range is used. tau sets only how long the
dip lasts, not how deep it is."""
import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bsfcmodel import Engine, Vehicle, load_yaml
from bsfcmodel.analysis import calibrate_all

LEAN_MISFIRE = 0.85        # Heywood, mid-load lean limit for a 2-valve engine (0.80-0.85)
X_RANGE = (0.2, 0.35, 0.5)  # typical port/manifold wall-film fractions (ASSUMED range)

d0 = load_yaml(os.path.join(ROOT, "engines/guzzi_v35_vhb26.yaml"))
v = Vehicle(load_yaml(os.path.join(ROOT, "engines/bike_guzzi_v35.yaml")))


def snaps(e, label):
    print(f"\n{label}")
    print(" from            to slide   phi_new   phi_min at X = " + " / ".join(f"{x:.2f}" for x in X_RANGE))
    worst = 9.0
    for mph in (30, 50):
        c = v.cruise(e, mph)
        n = c["rpm"]; s1 = e.slide
        r1 = e.point(n, s1)
        for s2 in (0.3, 0.5, 1.0):
            r2 = e.point(n, s2, iters=6)
            ratio = r1["fuel"] / r2["fuel"]
            mins = [r2["phi"] * (1 - x * (1 - ratio)) for x in X_RANGE]
            worst = min(worst, mins[1])
            flag = "  <- below lean misfire" if min(mins) < LEAN_MISFIRE else ""
            print(f" {mph} mph {n:4.0f} rpm  {s2:4.2f}     {r2['phi']:5.2f}     " + " / ".join(f"{m:4.2f}" for m in mins) + flag)
    return worst


e = Engine(d0); calibrate_all(e, v)
fit = {k: getattr(e.carb, k) for k in ("kappa_pilot", "main_scale", "needle_ann_ref_mm2")}
snaps(e, "Stock (calibrated)")
for name, ch in (("Pilot jet 45 -> 40", dict(pilot_jet=40)), ("Needle clip one notch leaner", dict(clip=2)),
                 ("All fuel 5% less (trim)", dict(trim=0.95))):
    e2 = Engine(d0); e2.cal.update(e.cal)
    for k, x in fit.items():
        setattr(e2.carb, k, x)
    for k, x in ch.items():
        setattr(e2.carb, k, x)
    snaps(e2, name)
