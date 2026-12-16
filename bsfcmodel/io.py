"""Load engine and vehicle definitions from YAML, with `base:` inheritance."""
import os
import yaml


def _merge(a, b):
    out = dict(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and k != "carb":
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        d = yaml.safe_load(f)
    if "base" in d:
        base = load_yaml(os.path.join(os.path.dirname(path), d["base"]))
        base.pop("target", None)
        d = _merge(base, {k: v for k, v in d.items() if k != "base"})
    return d
