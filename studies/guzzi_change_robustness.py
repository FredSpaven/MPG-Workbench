import sys,copy; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))))
from bsfcmodel import Engine, Vehicle, load_yaml
from bsfcmodel.cycle import FuelMap, wmtc
R=sys.path[0]+'/engines/'

# LEGACY: this study uses the earlier table carb (phi by load band), kept for
# comparison. The crank-angle circuit carb studies are in guzzi_carb_changes.py.
def _table_carb(d):
    d = dict(d)
    d["carb"] = {"type": "dellorto_vhb", "bore_mm": 26, "n_cyl_fed": 1, "duty": 0.35}
    d["intake"] = {"runner_len_mm": 320, "runner_d_mm": 28, "loss_k": 1.0}
    d.pop("calibration", None)
    return d
d0=_table_carb(load_yaml(R+'guzzi_v35_vhb26.yaml')); b0=load_yaml(R+'bike_guzzi_v35.yaml')
def mk(d,cal,po=0.0):
    e=Engine(d); e.cal.update(cal); e.carb.phi_offset=po; return e
def res(e,b):
    v=Vehicle(b); return v.cruise(e,60)['mpg'], wmtc(FuelMap(e),v)['mpg']
def vd(**kw):
    d=copy.deepcopy(d0); d['valves'].update(kw); return d
cases=[('Gearing 10% taller (input pair)',d0,dict(b0,primary=b0['primary']*0.9),0),
       ('Gearing 20% taller (input pair)',d0,dict(b0,primary=b0['primary']*0.8),0),
       ('Mixture 5% leaner',d0,b0,-0.05),
       ('Mixture 10% leaner',d0,b0,-0.10),
       ('Early IC (35 ABDC)',vd(ic_abdc=35),b0,0),
       ('Late IC (70 ABDC)',vd(ic_abdc=70),b0,0),
       ('Less overlap',vd(io_btdc=10,ec_atdc=7),b0,0),
       ('More overlap',vd(io_btdc=26,ec_atdc=23),b0,0)]
for cname,cal in [('35CV',{'cht':0.65}),('27hp',{'cht':3.5})]:
    base=res(mk(d0,cal),b0); print(cname,'base',[round(x,1) for x in base])
    for n,d,b,po in cases:
        r=res(mk(d,cal,po),b); print(f"  {n:22s} 60mph {100*(r[0]/base[0]-1):+5.1f}%  WMTC {100*(r[1]/base[1]-1):+5.1f}%")
