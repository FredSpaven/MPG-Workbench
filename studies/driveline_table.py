"""Gearbox and bevel losses at steady speeds in top against the old flat 10%,
with the cases warm and cold. No engine model needed."""
import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bsfcmodel import Vehicle, load_yaml

v = Vehicle(load_yaml(os.path.join(ROOT, "engines", "bike_guzzi_v35.yaml")))
print("15 C air. W. mph, state, wheel power, bevel drag, bevel load, gearbox drag, gearbox load, total, % of engine power, drag share %")
for mph in (30, 50, 70):
    u = mph * 1.609344 / 3.6; p = v.road_power(u)
    for lab, t in (("warm", None), ("10 min", 600.0), ("start", 0.0)):
        v.driveline.set_state(15.0, t)
        s = v.driveline.split(p, *v.shaft_rpm(u, 5)); L = s["engine"] - p
        print(f"{mph:3d} {lab:7s}{p:7.0f}" + "".join(f"{s[k]:7.0f}" for k in ("bevel_drag", "bevel_load", "gearbox_drag", "gearbox_load"))
              + f"{L:7.0f}{100 * L / s['engine']:7.1f}{100 * (s['bevel_drag'] + s['gearbox_drag']) / L:7.0f}")
