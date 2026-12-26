from pathlib import Path
import shutil
from zipfile import ZipFile,ZIP_DEFLATED
dest=Path('/mnt/data/liflow/thiophosphate_v1plus')
dest.mkdir(exist_ok=True)
path=dest/'LiFlow-PS4-V1plus.zip'
with ZipFile(path,'w',ZIP_DEFLATED) as z:
 for p in Path('.').iterdir():
    if not p.is_file():continue
    z.write(p,'thiophosphate_v1plus/'+p.name)
    if p.name in ['report.md','training_data.csv','supplement.csv','comparison.csv','split.json','P_thiophosphate.pt']:shutil.copyfile(p,dest/p.name)
 for f in ['core.py','data/elements.npy','liflow-src/LICENSE','liflow-src/liflow/utils/geometry.py','liflow-src/liflow/model/models.py','liflow-src/liflow/model/layers.py','liflow-src/ckpt/P_universal.ckpt','liflow-src/ckpt/C_universal.ckpt']:
    z.write('../liflow_1224/'+f,'liflow_1224/'+f)
with ZipFile(path) as z:assert z.testzip() is None
