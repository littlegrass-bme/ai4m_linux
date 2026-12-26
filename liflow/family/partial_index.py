"""Snapshot MP identifiers visible in unfinished Zenodo volumes. Raw matches are provisional."""
import csv, mmap, re
from pathlib import Path
from collections import defaultdict
root=Path(__file__).resolve().parent
seen=defaultdict(set)
for path in sorted(Path('/mnt/data/liflow').glob('data.tar.gz.part.a?')):
    if not path.stat().st_size:
        continue
    with path.open('rb') as stream, mmap.mmap(stream.fileno(),0,access=mmap.ACCESS_READ) as mapped:
        for number in re.findall(rb'mp_(\d+)\.npy',mapped):
            seen['mp-'+number.decode()].add(path.suffix[1:])
lookup={}
for source in [root/'mp.csv']:
    with source.open() as stream:
        for row in csv.DictReader(stream):
            lookup[row['material_id']]=row
with (root/'partial.csv').open('w') as f:
    writer=csv.writer(f)
    writer.writerow(['material_id','volumes','formula','space_group_number'])
    for key,parts in seen.items():
        row=lookup.get(key,{})
        writer.writerow([key,' '.join(sorted(parts)),row.get('formula'),row.get('space_group_number')])
print(len(seen),len(seen.keys() & lookup.keys()))
