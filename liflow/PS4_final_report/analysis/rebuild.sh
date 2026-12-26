set -eu
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD/experiments"
sha256sum -c experiments/locked.sha256
python analysis/audit.py
python analysis/physical.py
python analysis/compare.py > tables/stats.txt
python analysis/paired.py
python analysis/zig_results.py > tables/zig.txt
python analysis/verify.py
python analysis/extra.py
python analysis/figures.py
