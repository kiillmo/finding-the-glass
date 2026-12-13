#!/bin/zsh
# index + label join per scan, 10 cores, same settings as the Dec 6 apartment run (fuse.py defaults: target 30, maxcams 120, group 200k)
P=$HOME/dsan6000-final/env-spark/bin/python; J=~/dsan6000-final/finish/join; L=~/dsan6000-final/finish/logs
for s in "$@"; do
  caffeinate -i $P $J/fuse_scan.py index --scan $s --master 10 > $L/index_$s.log 2>&1; echo "$s index rc $?"
  caffeinate -i $P $J/fuse_scan.py fuse --scan $s --master 10 --mod 1 --tag $s > $L/join_$s.log 2>&1; echo "$s join rc $?"
  $P $J/summarize.py $s > $L/summary_$s.log 2>&1; echo "$s summary rc $?"
done
