#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
mkdir -p run
date -Is
python -u - <<'PY'
import torch, numpy as np, scipy, sys, hashlib, json
from pathlib import Path
print(sys.version,torch.__version__,torch.cuda.get_device_name(0),np.__version__,scipy.__version__)
p=Path('data')
for key,d in json.loads((p/'manifest.json').read_text())['sets'].items():
    assert hashlib.sha256((p/(key+'.npz')).read_bytes()).hexdigest()==d['sha256']
for symbol in ['Zig','Si','Sn']:
    with np.load(p/(symbol+'650.npz')) as a:
        for t in (700,800,900):
            k=p/(symbol+str(t)+'.npz')
            if not k.exists():np.savez(k,x=a['x'],cell=a['cell'],z=a['z'],T=t,dt=a['dt'])
            with np.load(k) as b:
                assert b['T']==t and all(np.array_equal(a[key],b[key]) for key in ('x','cell','z'))
PY
python -u features.py
python -u fit.py > run/fit.log
grep -E 'FIT_GUEST|FIT_FINAL|FIT_DONE' run/fit.log
python -u verify.py
python -u roll.py
date -Is
echo ROLLOUT_DONE
