"""Logged-route import: a GPX track (phone or GPS unit) becomes a 1 s speed
trace and a road-grade trace for run_cycle / cycle_thermal.

Handling, all deliberately simple:
  distance  great-circle between fixes, summed
  position  latitude and longitude averaged over 5 fixes (GPS jitter)
  speed     distance resampled to 1 s and differentiated, then a 5 s moving
            average (GPS position noise)
  elevation smoothed over 400 m of distance before taking the slope (GPS
            height is noisy; a raw slope would invent hills); grade clipped
            to +-15%
  stops     speed under 4 km/h counts as stopped (idling); stops longer than
            max_idle_s are assumed engine-off
  gaps      a gap of more than 30 s between fixes is reported, as the trace
            across it is a straight-line guess
"""
import math
import xml.etree.ElementTree as ET
from datetime import datetime
import numpy as np

R_EARTH = 6371000.0


def _t(s):
    s = s.strip().replace("Z", "+00:00")
    return datetime.fromisoformat(s).timestamp()


def read_gpx(path):
    """Returns arrays t (s), lat, lon (deg), ele (m, NaN if absent)."""
    root = ET.parse(path).getroot()
    pts = []
    for el in root.iter():
        if el.tag.endswith("trkpt") or el.tag.endswith("rtept"):
            t = e = None
            for c in el:
                if c.tag.endswith("time"):
                    t = _t(c.text)
                elif c.tag.endswith("ele"):
                    e = float(c.text)
            if t is not None:
                pts.append((t, float(el.get("lat")), float(el.get("lon")), np.nan if e is None else e))
    if len(pts) < 10:
        raise ValueError(f"{path}: fewer than 10 timed points")
    pts.sort()
    a = np.array(pts)
    return a[:, 0] - a[0, 0], a[:, 1], a[:, 2], a[:, 3]


def _smooth(x, n):
    if n <= 1:
        return x
    k = np.ones(n) / n
    return np.convolve(np.pad(x, (n // 2, n - 1 - n // 2), mode="edge"), k, mode="valid")


def load_gpx(path, speed_window_s=5, ele_window_m=400.0, max_grade=0.15, stop_kmh=4.0,
             pos_window=5, climb_step_m=3.0):
    """Returns dict(speed_kmh, grade, km, climb_m, duration_s, gaps)."""
    t, lat, lon, ele = read_gpx(path)
    # position jitter adds false distance and false speed when stopped
    lat, lon = _smooth(lat, pos_window), _smooth(lon, pos_window)
    la, lo = np.radians(lat), np.radians(lon)
    dla, dlo = np.diff(la), np.diff(lo)
    h = np.sin(dla / 2) ** 2 + np.cos(la[:-1]) * np.cos(la[1:]) * np.sin(dlo / 2) ** 2
    ds = 2 * R_EARTH * np.arcsin(np.sqrt(np.clip(h, 0, 1)))
    s = np.concatenate([[0.0], np.cumsum(ds)])
    keep = np.concatenate([[True], np.diff(t) > 0])          # drop duplicate times
    t, s, ele = t[keep], s[keep], ele[keep]
    gaps = [(float(t[i]), float(t[i + 1] - t[i])) for i in range(len(t) - 1) if t[i + 1] - t[i] > 30]
    tt = np.arange(0.0, t[-1] + 1.0)
    s1 = np.interp(tt, t, s)
    v = _smooth(np.gradient(s1), speed_window_s)
    v[v * 3.6 < stop_kmh] = 0.0
    if np.all(np.isnan(ele)):
        grade = np.zeros_like(tt); climb = 0.0
    else:
        ok = ~np.isnan(ele)
        sg = np.arange(0.0, s[-1] + 10.0, 10.0)                # 10 m distance grid
        eg = np.interp(sg, s[ok], ele[ok])
        eg = _smooth(eg, max(1, int(ele_window_m / 10.0)))
        gg = np.clip(np.gradient(eg, sg), -max_grade, max_grade)
        grade = np.interp(s1, sg, gg)
        climb = 0.0; ref = eg[0]                              # climb with a dead band
        for x in eg:
            if x > ref + climb_step_m:
                climb += x - ref; ref = x
            elif x < ref - climb_step_m:
                ref = x
    return dict(speed_kmh=v * 3.6, grade=grade, km=float(np.sum(v) / 1000.0),
                climb_m=climb, duration_s=len(tt), gaps=gaps)


def run_route(fmap, veh, route, max_idle_s=120, **kw):
    """Fuel over a logged route on one fuel map (see cycle.run_cycle)."""
    from .cycle import run_cycle
    r = run_cycle(fmap, veh, route["speed_kmh"], grade=route["grade"], max_idle_s=max_idle_s, **kw)
    r.update(climb_m=route["climb_m"], gaps=route["gaps"])
    return r


def route_thermal(engine, veh, thermal, route, tm=None, max_idle_s=120, **kw):
    """Logged route with the thermal model, as one part."""
    from .cycle import cycle_thermal
    if thermal.c["warmup"]:
        kw.setdefault("trip_km", route["km"])   # a logged ride is its own trip from cold
    r = cycle_thermal(engine, veh, thermal, {1: route["speed_kmh"]}, None, tm=tm,
                      grades={1: route["grade"]}, max_idle_s=max_idle_s, **kw)
    r.update(climb_m=route["climb_m"], gaps=route["gaps"])
    return r
