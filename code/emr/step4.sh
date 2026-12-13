#!/bin/bash
# step4.sh CLUSTER WORKERS RUN SCAN  -> one spark-submit of the unchanged fuse_emr.py on one scan's local maps
export AWS_PROFILE=${AWS_PROFILE:-default} AWS_REGION=us-east-2 AWS_PAGER=
B=s3://YOUR_BUCKET/dsan6000; P=$B/input4/$4/points.parquet; [ $4 = apt ] && P=$B/input/points2.parquet
CMD="DSAN_ROOT=/mnt/dsan/$4/ spark-submit --master yarn --deploy-mode client --driver-memory 6g --num-executors $2 --executor-cores 8 --executor-memory 9g --conf spark.executor.memoryOverhead=12g --conf spark.scheduler.minRegisteredResourcesRatio=1.0 --conf spark.scheduler.maxRegisteredResourcesWaitingTime=120s $B/code4/fuse_emr.py fuse --mod 1 --master $2 --tag $3_$4 --points $P --out $B/results4/labeled/$3_$4_w$2 --rec $B/results4/"
aws emr add-steps --cluster-id $1 --query "StepIds[0]" --output text --steps "[{\"Name\":\"fuse w$2 $3 $4\",\"ActionOnFailure\":\"CONTINUE\",\"Type\":\"CUSTOM_JAR\",\"Jar\":\"command-runner.jar\",\"Args\":[\"bash\",\"-c\",\"$CMD\"]}]"
