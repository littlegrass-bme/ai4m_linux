set -eu
for h in Cl I;do for o in 0 100;do for r in {1..5};do for f in actual_XDATCAR frame_numbers.dat;do echo "https://raw.githubusercontent.com/bjmorgan/data_argyrodite_disorder/HEAD/data/Li6PS5$h/${o}p/run$r/$f.gz raw/$h-$o-$r-$f.gz";done;done;done;done > urls
xargs -P 6 -n2 sh -c 'curl --retry 2 --max-time 30 -fsSL "$0" -o "$1" && gzip -t "$1"' < urls
sha256sum raw/* > raw.sha256
