set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -u train.py > train.log
python -u bench.py dev p120extra p360extra > dev.log
python -u analyze.py select > selection.log
tag=$(python -c 'import json;print(json.load(open("selection.json"))["selected"])')
cp "${tag%extra}.pt" P_thiophosphate.pt
python -u bench.py test "$tag" > test.log
python -u analyze.py validate > validate.log
