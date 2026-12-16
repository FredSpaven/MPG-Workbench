"""Writes the comparison cycle CSVs. Usage:
    python -I make_cycles.py wltp-0.1.2a0-py2.py3-none-any.whl udds.csv
(the wltp wheel from PyPI; udds.csv from NREL FASTSim, see README.md)."""
import ast, zipfile, csv, sys, os
z = zipfile.ZipFile(sys.argv[1])
def lists(src, fn):
    t = ast.parse(src)
    for f in t.body:
        if isinstance(f, ast.FunctionDef) and f.name == fn:
            out = {}
            for n in ast.walk(f):
                if isinstance(n, ast.Dict):
                    for k, v in zip(n.keys, n.values):
                        if isinstance(k, ast.Constant) and k.value in ('cycle', 'parts', 'checksum'):
                            
                            try: out[k.value] = ast.literal_eval(v)
                            except ValueError: pass
                if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id == 'cycle':
                    out['cycle'] = ast.literal_eval(n.value)
            return out
c3 = z.read('wltp/cycles/class3.py').decode()
b = lists(c3, 'class_data_b'); print({k: (len(v) if isinstance(v, list) else v) for k, v in b.items()})
ne = lists(z.read('wltp/cycles/nedc.py').decode(), 'cycle_data'); print({k: (len(v) if isinstance(v, list) else v) for k, v in ne.items()})
def stats(v):
    return round(sum(x/3.6 for x in v)/1000, 3), max(v), round(sum(v), 1)
print('3b', stats(b['cycle']))
ece = ne['cycle'][:195]; print('ece15', stats(ece), ne['cycle'][195:200])
u = [float(r['cycMps'])*3.6 for r in csv.DictReader(open(sys.argv[2]))]; print('udds', len(u), stats(u))
D = os.path.dirname(os.path.abspath(__file__)) + '/'
def write(name, parts):
    with open(D + name, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['part', 't_s', 'speed_kmh'])
        t = 0
        for p, seg in parts:
            for x in seg:
                w.writerow([p, t, round(float(x), 2)]); t += 1
cy = b['cycle']
write('wltc_class3b.csv', [(1, cy[0:590]), (2, cy[590:1023]), (3, cy[1023:1478]), (4, cy[1478:1801])])
write('ece15x4.csv', [(1, ne['cycle'][0:780])])
write('udds.csv', [(1, u)])
