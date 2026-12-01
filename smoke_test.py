"""Small CPU checks; no benchmark data or reconstructor weights required."""
from pathlib import Path
import math, sys
import torch

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'release'))
import kp_model as K
from extensions import spatial_operators as S, interval_readouts as E

torch.set_num_threads(2)
torch.manual_seed(13)
x=torch.rand(1,28,16,16); xp=x+0.01*torch.randn_like(x)
mask=torch.rand(16,16)+0.1
y=K.Phi(x,mask)
z=x+0.1*torch.randn_like(x)
pr=K.project(z,y,mask)
assert float((K.Phi(pr,mask)-y).abs().max())<2e-5
print('PASS: CASSI projection')

f=K.features(x,xp,y,mask)
for name in ['DPU','SSR','L9','DAUHST','RDLUF','MSTPP']:
    model=K.load_calibration(ROOT/'release'/f'cal_{name}.pt')
    va,vb=model.variances(f)
    assert torch.isfinite(vb).all() and (vb>0).all()
print('PASS: all six calibration files and variance predictors')

G=K.camera('rgb'); d=torch.full_like(x,0.04); r=torch.tensor([0.01]*3)
g=torch.einsum('kc,nchw->nkhw',G,x)+0.02*torch.randn(1,3,16,16)
out=K.fuse(z,d,torch.eye(28),G,g,r)
M=0.04*torch.eye(28,dtype=torch.float64); GG=G.double()
V=GG@M@GG.T+torch.diag(r.double())
jit=1e-9*(GG@M@GG.T).diagonal().mean();V=V+jit*torch.eye(3,dtype=torch.float64)
gain=M@GG.T@torch.linalg.inv(V)
ref=z.double()+torch.einsum('ck,nkhw->nchw',gain,g.double()-torch.einsum('kc,nchw->nkhw',GG,z.double()))
assert float((out-ref).abs().max())<1e-6
print('PASS: pixel update vs dense reference')

for spatial in ['pixel','avg2','avg4','psf']:
    cam=S.Camera(G,spatial,28)
    xx=torch.randn(1,28,16,16,dtype=torch.float64);gg=cam.G(xx);zz=torch.randn_like(gg)
    lhs=(gg*zz).sum();rhs=(xx*cam.GT(zz)).sum()
    assert float((lhs-rhs).abs())<1e-10
print('PASS: four spatial camera adjoints')
cam=S.Camera(G,'avg2',28)
sd=torch.full_like(x,0.2,dtype=torch.float64)
Kb=torch.eye(28,dtype=torch.float64)
model=S.Model(sd,Kb,beta=0.2,sig_h=0.75)
rv=torch.tensor(0.01,dtype=torch.float64)
rr=torch.randn_like(cam.G(x))
pre=cam.diag_pre(sd,Kb)+rv
delta,it,rel,bound=S.delta(cam,model,rr,rv,pre,tol=1e-10,maxit=200)
assert rel<1e-10 and torch.isfinite(delta).all()
print(f'PASS: spatial PCG, true relative residual {rel:.2e} ({it} iterations)')

mu=torch.zeros(1,3,dtype=torch.float64);cov=torch.eye(3,dtype=torch.float64)[None]
lo=torch.zeros_like(mu);hi=torch.full_like(mu,math.inf)
mean,var=E.ep_box(mu,cov,lo,hi)
assert float((mean-math.sqrt(2/math.pi)).abs().max())<1e-12
assert float((var.diagonal(dim1=-2,dim2=-1)-(1-2/math.pi)).abs().max())<1e-12
print('PASS: scalar truncation / diagonal multi-channel EP')
print('All smoke checks passed.')
