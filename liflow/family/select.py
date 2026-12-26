"""Select Li-P-S candidates from original LiFlow universal index files."""
import csv
from pathlib import Path
import sys
from ase.formula import Formula

root = Path(sys.argv[1])
files = sorted(root.glob('train_*K.csv')) + sorted(root.glob('test_*K.csv'))
if not files:
    raise SystemExit('Expected train_*K.csv or test_*K.csv in the universal directory')
targets = ['Li10GeP2S12','Li10SiP2S12','Li10SnP2S12','Li3PS4','Li7P3S11','Li6PS5Cl','Li6PS5Br','Li6PS5I']
matches = []
for path in files:
    with path.open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            composition = Formula(row['comp']).reduce()[0]
            if not {'Li','P','S'} <= set(composition.count()):
                continue
            target = next((t for t in targets if composition == Formula(t)), 'other Li-P-S')
            matches.append([path.name,row['name'],row['comp'],row['temp'],target])
writer = csv.writer(sys.stdout)
writer.writerow(['index','name','comp','temp','target'])
writer.writerows(matches)
