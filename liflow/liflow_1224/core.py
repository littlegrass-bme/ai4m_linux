"""Pinned LiFlow DualPaiNN for forward evaluation only. See liflow-src/LICENSE."""
from pathlib import Path
import sys,hashlib,types
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'deps'))
import torch
from scipy.spatial import cKDTree
from itertools import product
class NeighborList:
    def __init__(self,cutoff,full_list):
        assert full_list
        self.rc=cutoff
    def compute(self,quantities,points,box,periodic):
        # Enumerate periodic images explicitly, including the second image for short cells.
        inv=np.linalg.inv(box)
        assert np.max(self.rc*np.linalg.norm(inv,axis=0))<1
        shift=np.floor(points@inv).astype(np.int64)
        x=points-shift@box
        shifts=np.array(list(product((-1,0,1),repeat=3)))
        images=(x[None]+(shifts@box)[:,None]).reshape(-1,3)
        bounds=(images>=x.min(0)-self.rc)&(images<=x.max(0)+self.rc)
        ids=np.where(bounds.all(1))[0]
        coo=cKDTree(x).sparse_distance_matrix(cKDTree(images[ids]),self.rc,output_type='coo_matrix')
        mask=coo.data>1e-8
        src=coo.row[mask];idx=ids[coo.col[mask]];dst=idx%len(x)
        return src,dst,shifts[idx//len(x)]+shift[src]-shift[dst]
from torch import nn
import torch,collections
def load_official(p):
 safe=[dict,list,int,collections.defaultdict]
 for name in torch.serialization.get_unsafe_globals_in_checkpoint(p):
  if name.startswith("omegaconf.") or name=="typing.Any":safe.append((type(name.split('.')[-1],(),{}),name))
 with torch.serialization.safe_globals(safe):
  return torch.load(p,map_location='cpu',weights_only=True)

def verified(rel,expected):
    b=(ROOT/'liflow-src'/rel).read_bytes()
    if rel.endswith('.py'):b=b.replace(b'\r\n',b'\n')
    assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==expected,rel
    return b

def scatter_sum(x,idx,dim,dim_size):
    assert dim==0
    return x.new_zeros((dim_size,*x.shape[1:])).index_add_(0,idx,x)
# Use the unmodified network math from the MIT sources. Remove type-only and extension imports.
def import_net():
    import ast
    ns={'torch':torch,'nn':nn,'np':np,'math':__import__('math'),'scatter_sum':scatter_sum,'Data':dict,'NeighborList':NeighborList}
    for name,sha in [('utils/geometry','10e1d2cd6a08ff874c306426810868558b0043a0'),('model/layers','61440cac2080d0c175d17cece68c2ef8c7480b89'),('model/models','4923d798bca9e81ddf9bad8ca50a012f08219896')]:
        tree=ast.parse(verified('liflow/'+name+'.py',sha))
        tree.body=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))]
        import __future__
        exec(compile(tree,name,'exec',flags=__future__.annotations.compiler_flag),ns)
    return ns['DualPaiNN']
DualPaiNN=import_net()
def getmodel(kind='P'):
    verified('ckpt/'+kind+'_universal.ckpt',{'P':'95410cbb574987235b0eb81f25fdc0a596723895','C':'d45c28ec05931c424eb75714383441a7dd44e52e'}[kind])
    state=load_official(ROOT/'liflow-src/ckpt'/(kind+'_universal.ckpt'))['state_dict']
    model=DualPaiNN(64,20,3,77,5.,.5,1000.)
    model.load_state_dict({k[6:]:v for k,v in state.items()},strict=True)
    model.eval().requires_grad_(False)
    return model.to(device)
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.set_num_threads(3)
torch.manual_seed(643)
def ten(a,dtype=torch.float32):return torch.as_tensor(a,dtype=dtype,device=device)
class Set:
    def __init__(self,name):
        p=np.load(ROOT/'data'/(name+'.npz'))
        self.name=name;self.x=p['x'];self.cell=p['cell'];self.z=p['z']
        self.inv=np.linalg.inv(self.cell)
        self.temp=float(p['T']);self.n=len(self.z);self.dt=float(p['dt'])
        self.mass=np.array([{3:6.94,14:28.085,15:30.973761998,16:32.06,32:72.63,50:118.71}[i]for i in self.z])
        self.elements=np.load(ROOT/'data/elements.npy')[self.z]
        assert self.elements.min()>=0
        self.li=self.z==3
        self.std=np.sqrt(8.617333262145e-5*self.temp/self.mass)*np.where(self.li,10.,.316)
        self.nl=NeighborList(cutoff=5.,full_list=True)
    def graph(self,x):
        a=[];b=[];s=[]
        for j,r in enumerate(x):
            ii,jj,ss=self.nl.compute(quantities='ijS',points=np.asarray(r,np.float64),box=self.cell,periodic=True)
            a.append(ii+j*self.n);b.append(jj+j*self.n);s.append(ss@self.cell)
        size=len(x)*self.n
        return dict(positions_1=ten(x.reshape(-1,3)),elements=ten(np.tile(self.elements,len(x)),torch.long),temp=ten(np.full(size,self.temp)),edge_index=ten(np.stack([np.concatenate(a),np.concatenate(b)]),torch.long),shifts=ten(np.concatenate(s)))
    def centered(self,dx,framework=True):
        use=~self.li if framework else np.ones(len(self.li),bool)
        return dx-np.average(dx[...,use,:],weights=self.mass[use],axis=-2)[...,None,:]
def headvec(model):
    layer=model.output_block.mlp_s[-1]
    return np.r_[layer.weight.detach().cpu().numpy()[0],layer.bias.detach().cpu().numpy()]
def applyhead(model,w):
    layer=model.output_block.mlp_s[-1]
    with torch.no_grad():
        layer.weight.copy_(ten(w[:-1])[None]);layer.bias.copy_(ten(w[-1:]))
def flow_batch(model,s,starts,rng,hook=None):
    x=s.x[starts];d=s.x[starts+67]-x
    noise=rng.normal(size=d.shape)*s.std[None,:,None]
    u=rng.uniform(size=(len(x),1,1))
    g=s.graph(x);g['positions_2']=ten((x+noise*(1-u)+u*d).reshape(-1,3));g['time']=ten(np.repeat(u[:,0,0],s.n))
    y=ten((d-noise).reshape(-1,3))
    if hook is None:return model(g),y
    a=model.output_block.linear_v.register_forward_hook(lambda m,ins,o:hook.update(v=o[...,0]))
    b=model.output_block.mlp_s[-1].register_forward_pre_hook(lambda m,ins:hook.update(phi=ins[0].squeeze(1)))
    pred=model(g);a.remove();b.remove()
    return pred,y
