"""Independent noise batch for the two principal holdouts, no further fitting."""
import metrics,csv
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent
D=R/'repeat';D.mkdir(exist_ok=True)
(D/'roll').mkdir(exist_ok=True)
# Clone the run function's RNG choice in a separate module for an unambiguous saved seed.
assert '20261225' in (R/'roll_repeat.py').read_text()
import roll_repeat
roll_repeat.root=D/'roll'
for k in ['Zig650','Zig700','Zig800','Zig900','LGPS900']:
    roll_repeat.run(k,['base','short','single','full'])
metrics.O=D
metrics.main()
with (D/'summary.csv').open(encoding='utf-8-sig') as f:rs=list(csv.DictReader(f))
for m in ('base','short','single','full'):
    print('REPEAT',m,np.mean([float(v['abs_rel_error']) for v in rs if v['system'].startswith('Zig') and v['model']==m]),[v['abs_rel_error']for v in rs if v['system']=='LGPS900' and v['model']==m])
print('REPEAT_DONE')
