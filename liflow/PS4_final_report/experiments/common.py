from pathlib import Path
import sys
E=Path(__file__).resolve().parent
D=E.parents[1]
B=D/'thiophosphate_v1plus'
V=D/'thiophosphate'
sys.path.insert(0,str(B))
import metrics,study
from metrics import *
study.out=metrics.out=E
keys=['LGPS650','LGPS900','LGPS1150','M24_600','M24_800']
def weight(i,j=0):
 if j==0 and i in (1,2):return (V if i==1 else B)/'P_thiophosphate.pt'
 return E/f'A{i}_{j}.pt'
def load(P,i,j=0):
 if i:P.load_state_dict(torch.load(weight(i,j),weights_only=True,map_location='cpu'))
def safe(key,tag,P,C,s=None,seed=None):
 try:roll(key,tag,P,C,s,seed)
 except (AssertionError,FloatingPointError) as ex:
    import traceback
    (E/f'{key}-{tag}.failure').write_text(traceback.format_exc())
    print('FAILED',key,tag,ex,flush=True)
