set -eu
export PATH=$HOME/miniforge3/envs/mlip_ens/bin:$PATH OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
while [ "$(find ../ps4_sources/md -name '*.npz'|wc -l)" -lt 44 ]; do
 if ! pgrep -f '^python -u md_run.py' >/dev/null;then echo 'check MD';exit 1;fi
 sleep 10
done
sleep 2
python qc.py --final
bash run_v3.sh
python audit.py
python robust.py
python compare_v2.py > comparison.log
