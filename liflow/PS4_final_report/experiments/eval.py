from common import *
P,C=core.getmodel(),core.getmodel('C')
for i,j in [(0,0)]+[(i,j) for j in range(3) for i in range(1,5) if j or i>2]:
 load(P,i,j)
 for idx,key in enumerate(keys):
    if i==0:
        import shutil
        shutil.copyfile(V/'runs'/f'{key}-baseextra.npz',E/'runs'/f'{key}-A0_0extra.npz')
        safe(key,'A0_rep_extra',P,C,seed=91000+idx)
    else:safe(key,f'A{i}_{j}extra',P,C)
