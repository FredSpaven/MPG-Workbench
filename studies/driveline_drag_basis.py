"""Where the driveline drag figures in bike_guzzi_v35.yaml come from: a parts
count for the gearbox and bevel box, printed as drag torque at 2,500 rpm on
each shaft with the manual's oils at 40 C.

Bearings  Palmgren no-load moment, f0 for an oil bath from the Schaeffler
          catalogue (medias, "Friction and increases in temperature").
          Schaeffler: oil above the lowest rolling element can triple f0.
Seals     ISO/TR 14179-1, nitrile lip: 2.429e-3 N m per mm of shaft.
Churning  Changenet and Velex low-Reynolds form (constants as given in Lund
          University thesis 8948437, table 1).
Sizes     gearbox balls 2 off 20x47x14, 2 off 15x42x13 (partsandparts.de kit
          for V35/V50); pinion taper rollers 47 mm OD, crown needle 50 mm OD,
          seal 90 mm OD (gutsibits.co.uk TRA92240, TRA92252, TRA90590, sold for
          V35 to V75). ASSUMED: everything marked so below.
"""
import math

REF_RPM = 2500.0
OUT_PER_CROWN = 31 / 8


def bearing(f0, dm, nu, n):
    """N m; dm in mm, nu in cSt."""
    x = nu * n
    return 1e-10 * f0 * (x ** (2 / 3) if x >= 2000 else 160.0) * dm ** 3


def churning(D, b, h, V0, nu_cSt, n, rho=890.0):
    """N m for a disc of diameter D and width b dipped h into V0 of oil (SI, nu in cSt)."""
    w = n * math.pi / 30; R = D / 2; nu = nu_cSt * 1e-6
    a = math.acos(max(-1.0, 1 - h / R))
    S = R * R * (2 * a - math.sin(2 * a)) + 2 * a * R * b
    cm = 1.366 * (h / D) ** 0.45 * (V0 / D ** 3) ** 0.1 * (w * w * R / 9.81) ** -0.6 * (w * R * R / nu) ** -0.21
    return 0.5 * rho * w * w * R ** 3 * S * cm


def seal(d):
    return 2.429e-3 * d


def basis(nu_gb=139.0, nu_bv=333.0, n=REF_RPM):
    nw = n / OUT_PER_CROWN
    k = 1 / OUT_PER_CROWN                       # crown torque seen at the pinion
    return {
        "clutch_shaft": dict(visc=2 * bearing(1.7, 31.0, nu_gb, n),        # ASSUMED two 6004-size balls
                             seal=seal(30)),                                # ASSUMED 30 mm
        "box, both": dict(visc=2 * bearing(2.0, 33.5, nu_gb, n) + 2 * bearing(2.3, 28.5, nu_gb, n)
                    + churning(0.080, 0.018, 0.020, 0.9e-3, nu_gb, n)      # ASSUMED gear sizes and dip
                    + churning(0.075, 0.018, 0.020, 0.9e-3, nu_gb, n),
                    seal=seal(30)),
        "bevel": dict(visc=2 * bearing(3.0, 33.5, nu_bv, n)
                      + k * (bearing(1.7, 77.5, nu_bv, nw)                 # ASSUMED 60 mm bore hub ball
                             + bearing(5.0, 45.0, nu_bv, nw)               # needle, 40 mm bore ASSUMED
                             + churning(0.155, 0.025, 0.030, 0.16e-3, nu_bv, nw)),   # ASSUMED crown size, dip
                      seal=seal(30) + k * seal(70)),                       # ASSUMED 70 mm hub
    }


if __name__ == "__main__":
    print(f"Drag at {REF_RPM:.0f} rpm on the shaft, manual oils at 40 C")
    for name, x in basis().items():
        t = x["visc"] + x["seal"]
        print(f"  {name:13s} {t:.3f} N m, viscous share {x['visc'] / t:.2f}")
