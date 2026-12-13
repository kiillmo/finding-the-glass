#!/bin/bash
# 2, 4, 8 workers x two runs x four scans, then terminate. Any exit (error, 3 h limit, cost stop) also terminates the cluster.
export AWS_PROFILE=${AWS_PROFILE:-default} AWS_REGION=us-east-2 AWS_PAGER=
cd "$(dirname "$0")"; C=$(cat ../cluster_id.txt); G=$(aws emr describe-cluster --cluster-id $C --query "Cluster.InstanceGroups[?InstanceGroupType=='CORE'].Id|[0]" --output text); [ -n "$G" ] && [ "$G" != None ] || { echo "no core group id"; exit 1; }; END=$((SECONDS+10800))
bye(){ aws emr terminate-clusters --cluster-ids $C; echo "$(date -u +%T) terminate sent"; }
trap bye EXIT
late(){ [ $SECONDS -gt $END ] && { echo "3 h limit"; exit 1; }; [ -f ../STOP ] && { echo "STOP file"; exit 1; }; }
SCANS=${SCANS:-"apt a3 a8 b7"}
for W in 2 4 8; do
  aws emr modify-instance-groups --cluster-id $C --instance-groups InstanceGroupId=$G,InstanceCount=$W 2>&1 | grep -v "^$"
  T=$((SECONDS+1800))
  while :; do late; N=$(aws emr list-instances --cluster-id $C --instance-group-id $G --instance-states RUNNING --query "length(Instances)" --output text); S=$(aws emr describe-cluster --cluster-id $C --query "Cluster.InstanceGroups[?Id=='$G'].Status.State|[0]" --output text); [ "$N" = $W ] && [ "$S" = RUNNING ] && break; [ $SECONDS -gt $T ] && { echo "no $W nodes after 30 min (have $N, $S)"; exit 1; }; sleep 15; done
  echo "$(date -u +%T) $W nodes ready"; sleep 45
  for R in r1 r2; do for SC in $SCANS; do
    I=$(./step4.sh $C $W $R $SC)
    while :; do late; S=$(aws emr describe-step --cluster-id $C --step-id $I --query Step.Status.State --output text); case $S in COMPLETED|FAILED|CANCELLED|INTERRUPTED) break;; esac; sleep 10; done
    echo "$(date -u +%T) w$W $R $SC $I $S $(aws s3 cp s3://YOUR_BUCKET/dsan6000/results4/${R}_${SC}_eomt_mod1_w$W.json - 2>/dev/null | grep -E '"(wall_s|kept)"' | head -2 | tr -d '\n ')"
  done; done
done
