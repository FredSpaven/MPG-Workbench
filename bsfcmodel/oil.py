"""Oil viscosity against temperature."""
import math


def walther(nu40, nu100):
    """ASTM D341 fit: log10(log10(nu + 0.7)) = A - B log10(T_K)."""
    t1, t2 = math.log10(313.15), math.log10(373.15)
    y1, y2 = math.log10(math.log10(nu40 + 0.7)), math.log10(math.log10(nu100 + 0.7))
    B = (y1 - y2) / (t2 - t1)
    A = y1 + B * t1
    return lambda T_C: 10 ** (10 ** (A - B * math.log10(T_C + 273.15))) - 0.7
