#!/bin/bash
# wait until the cluster has finished bootstrapping (WAITING), then run all sizes; terminate if it never gets there in 75 min
export AWS_PROFILE=${AWS_PROFILE:-default} AWS_REGION=us-east-2 AWS_PAGER=
cd "$(dirname "$0")"; C=$(cat ../cluster_id.txt); E=$((SECONDS+4500))
while :; do S=$(aws emr describe-cluster --cluster-id $C --query Cluster.Status.State --output text); echo "$(date -u +%T) $S"
  case $S in WAITING) break;; TERMINATING|TERMINATED|TERMINATED_WITH_ERRORS) echo "cluster ended: $(aws emr describe-cluster --cluster-id $C --query Cluster.Status.StateChangeReason --output text)"; exit 1;; esac
  [ $SECONDS -gt $E ] && { echo "not WAITING after 75 min"; aws emr terminate-clusters --cluster-ids $C; exit 1; }; sleep 30; done
exec ./run4.sh
