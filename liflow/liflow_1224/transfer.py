"""Additional training-data controls on Zig_2 and a fixed vs expanded Sn cell."""
from roll import run,ROOT,np
# Ong et al. 2013, Table 2: 1018 vs 979 A^3 per 50 atoms, Sn vs Ge.
# Isotropic expansion sensitivity only. Fractional coordinates are not relaxed.
factor=(1018/979)**(1/3)
for T in (650,700,800,900):
    k='SnVol'+str(T)
    a=np.load(ROOT/'data'/('Sn'+str(T)+'.npz'))
    np.savez(ROOT/'data'/(k+'.npz'),x=a['x']*factor,cell=a['cell']*factor,z=a['z'],T=T,dt=a['dt'])
    run('Zig'+str(T),['short','single'])
    run(k,['base','full'])
print('TRANSFER_DONE')
