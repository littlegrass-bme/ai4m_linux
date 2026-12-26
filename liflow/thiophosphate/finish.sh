set -eu
until [ -s runs/M53_800-p360extra.npz ];do sleep 3;done
python -u analyze.py select
tag=$(python -c 'import json;print(json.load(open("selection.json"))["selected"])')
cp "${tag%extra}.pt" P_thiophosphate.pt
python -u bench.py test "$tag"
python -u analyze.py validate
python -u lgps.py "$tag"
