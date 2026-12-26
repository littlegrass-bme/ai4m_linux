"""Predict Li tracer diffusivity for an ordered periodic structure on CUDA."""
from metrics import *
from ase.io import read
from ase import Atoms
import argparse, hashlib

def predict(file,temp,seed,base):
    assert torch.cuda.is_available(), 'Requires CUDA'
    a=read(file,index=0)
    if not a.pbc.all() or not {3,15,16}.issubset(a.numbers):raise ValueError('Expected periodic Li-P-S structure')
    for site in a.info.get('occupancy',{}).values():
        if len(site)!=1 or not np.isclose(sum(site.values()),1):raise ValueError('Resolve partial occupancies first')
    if max(5*np.linalg.norm(np.linalg.inv(a.cell.array),axis=0))>=1:raise ValueError('Please build a larger supercell')
    sites=[dict(xyz=x,species=[dict(element=e)]) for x,e in zip(a.positions,a.get_chemical_symbols())]
    s=Target(dict(structure=dict(lattice=dict(matrix=a.cell.array),sites=sites),
                  temperature=temp,ionic_conductivity=np.nan,formula=a.get_chemical_formula()))
    path=out/'P_thiophosphate.pt'
    h=hashlib.sha256(file.read_bytes()+str((temp,seed)).encode()+(b'base' if base else path.read_bytes())).hexdigest()[:16]
    key=f'user{h}'
    tag='baseextra' if base else 'tunedextra'
    (out/'runs').mkdir(exist_ok=True)
    P,C=core.getmodel(),core.getmodel('C')
    if not base:P.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    roll(key,tag,P,C,s,seed)
    row,streams=score(key,tag,s)
    if row['failed'] or row['retry']>.1 or min(z['D'] for z in streams)<=0:raise RuntimeError('Failed trajectory checks')
    if base:
        coeff=json.loads((out/'selection.json').read_text())['by_temp'][str(temp)]
        print('MVL family calibrated D (cm^2/s)',row['D']*coeff)
    print(json.dumps(dict(formula=s.formula,K=temp,D_cm2_s=row['D'],per_stream=[z['D'] for z in streams],
          min_A=row['min_A'],alpha=row['alpha'],retry_fraction=row['retry'],trajectory=str(out/'runs'/f'{key}-{tag}.npz')),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('structure',type=Path)
    p.add_argument('temperature',type=int,choices=[600,800])
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--base',action='store_true')
    args=p.parse_args()
    predict(args.structure,args.temperature,args.seed,args.base)
