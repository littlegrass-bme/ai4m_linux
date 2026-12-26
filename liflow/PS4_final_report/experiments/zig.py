from common import *
from ase.io import read
import hashlib
path=E/'qi_zig2_relaxed.cif'
assert hashlib.sha256(path.read_bytes()).hexdigest().startswith('aa7b9601066018')
a=read(path)
def target(t):
 sites=[dict(xyz=x,species=[dict(element=e)]) for x,e in zip(a.positions,a.get_chemical_symbols())]
 return Target(dict(structure=dict(lattice=dict(matrix=a.cell.array),sites=sites),temperature=t,ionic_conductivity=1,formula='LGPS'))
if __name__=='__main__':
 P,C=core.getmodel(),core.getmodel('C')
 for i in range(3):
    load(P,i)
    for t in [500,600,650,700,800,900]:
        safe(f'Z{t}',f'A{i}extra',P,C,target(t),seed=t+50000)
