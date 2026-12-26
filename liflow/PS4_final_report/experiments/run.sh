set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
for j in 0 1 2;do for i in 1 2 3 4;do
 if [ "$j" = 0 ] && [ "$i" -lt 3 ];then continue;fi
 if [ ! -f A${i}_${j}.json ];then python -u train.py "$i" "$j" > A${i}_${j}.log;fi
done; done
python -u eval.py > eval.log
