#!/bin/bash
# usage: queue_runner.sh <name>   (sk3)  runs the lines of queue_<name>.txt one at a time, in order; append lines to add jobs.
# One runner per GPU slot, so that engines never start together on a card. `touch queue_<name>.stop` ends it when the queue is empty.
N=$1; cd /lfs/skampere3/0/alexspan/norm-research/methods/taste_decomposition/rung2/pools_ext
touch queue_$N.txt queue_$N.done
while true; do
  n=$(wc -l < queue_$N.done); line=$(sed -n "$((n+1))p" queue_$N.txt)
  if [ -z "$line" ]; then [ -f queue_$N.stop ] && break; sleep 20; continue; fi
  echo "=== $(date) START: $line" >> queue_$N.log
  bash -c "$line" >> queue_$N.log 2>&1
  echo "=== $(date) END rc=$?: $line" >> queue_$N.log
  echo "$line" >> queue_$N.done
done
echo "QUEUE_STOPPED $(date)" >> queue_$N.log
