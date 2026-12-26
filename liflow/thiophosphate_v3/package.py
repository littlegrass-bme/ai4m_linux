from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import shutil
root=Path('/mnt/data/liflow/thiophosphate_v3')
root.mkdir(parents=True,exist_ok=True)
files=['P_thiophosphate.pt','report.md','heldout.csv','summary.csv','controls.csv','streams.csv','selection.json','resampling.csv','development.csv','dev_streams.csv','training.json','notes.md','report.py','groups.json','inventory.csv','audit.py','qc.csv','qc.py','source.sha256','md_run.py','inspect_mvl.py','structures.json','urls','raw.sha256','fetch.sh','prepare.py','run_v3.sh','comparison.csv','compare_v2.py','comparison.log','selection.log','train.py','analyze.py','bench.py','structure.py','lgps.py','robust.py','predict.py','study.py','metrics.py','requirements.txt','example.extxyz']
files+=list(Path('.').glob('transfer_*.csv'))
with ZipFile(root/'LiFlow-PS4-V3.zip','w',ZIP_DEFLATED) as z:
 for f in files:
    shutil.copy(f,root)
    z.write(f,'thiophosphate_v3/'+str(f))
 for f in ['core.py','data/elements.npy','liflow-src/LICENSE','liflow-src/liflow/utils/geometry.py','liflow-src/liflow/model/models.py','liflow-src/liflow/model/layers.py','liflow-src/ckpt/P_universal.ckpt','liflow-src/ckpt/C_universal.ckpt']:
    z.write('../liflow_1224/'+f,'liflow_1224/'+f)
