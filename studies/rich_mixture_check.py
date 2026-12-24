"""Check on kernels.eta_comb: work per kg of air against mixture, from an
equilibrium fuel-air cycle. Needs cantera (pip install cantera), which the
model itself does not use. Prints work relative to phi 1.2 with equilibrium and
with frozen products, over a range of pressure, residual and wall loss."""
import os, sys, warnings
import cantera as ct, numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bsfcmodel.kernels import eta_comb
np.set_printoptions(precision=4,suppress=True,linewidth=170)
sp={s.name:s for s in ct.Species.list_from_file('nasa_gas.yaml')}
f='C8H18,isooctane'; N=['N2','O2','CO2','CO','H2','H2O','OH','H','O','NO',f]
mk=lambda:ct.Solution(thermo='ideal-gas',species=[sp[n] for n in N])
def mix(phi):
    a=mk(); a.TPX=1000,1e5,{f:1,'O2':12.5/phi,'N2':47/phi}; return a
def prod(phi):  # frozen products: complete, or water-gas K=3.5 when rich, by low-temperature equilibrium
    b=mix(phi); b.TP=1740,1e5; b.equilibrate('TP'); return b.Y.copy()
def cyc(phi,loss,p1,xr,T1=360.,rc=10.5,eq=True):
    Yp=prod(phi); Y=(1-xr)*mix(phi).Y+xr*Yp
    g=mk(); g.TPY=T1,p1,Y; u1,s1,v1=g.u,g.s,g.v; g.SV=s1,v1/rc; u2=g.u; v=g.v
    # loss: share of fuel LHV energy lost to the walls at the top of the stroke
    lhv=44.4e6*(1-xr)*mix(phi)[f].Y[0]*min(1.0, 1 - 1.30*(1 - 1/phi))
    g.TPY=2500,p1*20,Yp; g.UV=u2-loss*lhv,v
    if eq: g.equilibrate('UV')
    u3,s3,T3=g.u,g.s,g.T
    if eq:
        for vv in np.geomspace(v,v1,60)[1:]:
            g.SV=s3,vv
            if g.T>1700: g.equilibrate('SV')
    else: g.SV=s3,v1
    return (u3-g.u-(u2-u1))/((1-xr)*(1-mix(phi)[f].Y[0])),T3
P=np.array([1,1.05,1.1,1.14,1.2,1.25,1.3,1.4])
H=np.array([p*eta_comb(p) for p in P])
for loss, p1, xr in ((0,.95e5,.05),(0,.5e5,.15),(.15,.5e5,.15),(.15,.95e5,.05),(.25,.5e5,.2)):
    e=[cyc(p,loss,p1,xr) for p in P]; fr=[cyc(p,loss,p1,xr,eq=False)[0] for p in P]
    w=np.array([x[0] for x in e])
    print(loss,p1,xr,'T3',int(e[0][1]),'work/air rel1.2',w/w[4],'eq/frozen',w/np.array(fr),'frozen rel1.2',np.array(fr)/fr[4])
print('model work rel1.2',H/H[4])
