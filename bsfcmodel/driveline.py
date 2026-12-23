"""Gearbox and bevel losses: for each case one loss in proportion to the power
passing through (tooth and loaded-bearing friction) and one drag that is there
whatever the load (bearings, seals, stirring), rising with speed and thick oil.

  load loss  = share of the power into the case x (nu / nu_ref)^-mesh_exp
               (thinner oil: slightly more tooth friction; the -0.05 exponent is
               the viscosity term of ISO/TR 14179-2)
  drag       = T_ref [(1 - a) + a ((nu n) / (nu_ref n_ref))^(2/3)] per shaft
               (Palmgren no-load law for the viscous share a; the rest is seals)
  oil        = Walther (ASTM D341) through the 40 and 100 C figures
  warm-up    T(t) = T_amb + rise (1 - exp(-t / tau)); viscosity is taken no
               colder than film_min_C, as thin films heat themselves

Shafts: the clutch shaft (engine speed) carries the small gear of the input
pair, so it alone changes speed with the primary ratio at a given road speed
and gear. The input and output shafts of the cluster share the box drag equally.
Neutral drag at a standstill is not modelled.
"""
import math

from .oil import walther

DEFAULTS = dict(
    n_ref=2500.0, mesh_exp=0.05, film_min_C=10.0, drag_scale=1.0,
    ref_ambient_C=15.0,          # ambient at which the cases reach case_C (ASSUMED)
)
W = math.pi / 30


class Driveline:
    def __init__(self, d, amb_C=15.0):
        c = self.c = dict(DEFAULTS, **d)
        self.boxes = {}
        for name in ("gearbox", "bevel"):
            b = c[name]
            oil = c["oils"][b["oil"]]; ref = c["oils"][b["ref_oil"]]
            self.boxes[name] = dict(b, nu=walther(*oil), nu_ref=walther(*ref)(40.0))
        self.set_state(amb_C)

    def set_state(self, amb_C=None, t_s=None):
        """Ambient, and seconds since a cold start (None: fully warm)."""
        if amb_C is not None:
            self.amb = amb_C
        c = self.c
        for b in self.boxes.values():
            rise = b["case_C"] - c["ref_ambient_C"]
            share = 1.0 if t_s is None else 1.0 - math.exp(-t_s / (60.0 * b["tau_min"]))
            b["T"] = self.amb + rise * share
            r = b["nu"](max(b["T"], c["film_min_C"])) / b["nu_ref"]
            b["load_now"] = b["load_loss"] * r ** -c["mesh_exp"]
            b["k"] = (r / c["n_ref"]) ** (2.0 / 3.0)

    def _drag(self, box, shaft, n):
        """W of drag on one shaft at n rpm."""
        T, a = shaft
        return self.c["drag_scale"] * T * (1 - a + a * box["k"] * n ** (2.0 / 3.0)) * n * W

    def split(self, p_wheel, n_out, n_in, n_clutch):
        """Engine power for a wheel power (W; negative = overrun), and its parts."""
        g, b = self.boxes["gearbox"], self.boxes["bevel"]
        out = {}
        p = p_wheel + self._drag(b, b["pinion_shaft"], n_out)
        out["bevel_drag"] = p - p_wheel
        q = p / (1 - b["load_now"]) if p > 0 else p * (1 - b["load_now"])
        out["bevel_load"] = q - p
        p = q + self._drag(g, g["box_shaft_each"], n_out) + self._drag(g, g["box_shaft_each"], n_in)
        out["gearbox_drag"] = p - q
        q = p / (1 - g["load_now"]) if p > 0 else p * (1 - g["load_now"])
        out["gearbox_load"] = q - p
        dc = self._drag(g, g["clutch_shaft"], n_clutch)
        out["gearbox_drag"] += dc
        out["engine"] = q + dc
        return out
