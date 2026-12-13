#!/bin/bash
# Run each .sql file in order through Athena (workgroup dsan6000), save stats + results to athena/out/<name>.json
export AWS_PROFILE=${AWS_PROFILE:-default} AWS_REGION=us-east-2 AWS_PAGER=
cd "$(dirname "$0")"; mkdir -p out
for f in "$@"; do
  n=$(basename $f .sql); q=$(cat $f)
  id=$(aws athena start-query-execution --work-group dsan6000 --query-execution-context Database=dsan6000,Catalog=AwsDataCatalog --query-string "$q" --query QueryExecutionId --output text 2>/dev/null || aws athena start-query-execution --work-group dsan6000 --query-string "$q" --query QueryExecutionId --output text)
  while :; do s=$(aws athena get-query-execution --query-execution-id $id --query QueryExecution.Status.State --output text); case $s in SUCCEEDED|FAILED|CANCELLED) break;; esac; sleep 1; done
  aws athena get-query-execution --query-execution-id $id --output json > out/$n.exec.json
  [ $s = SUCCEEDED ] && aws athena get-query-results --query-execution-id $id --output json > out/$n.results.json
  python3 -c "
import json;e=json.load(open('out/$n.exec.json'))['QueryExecution'];st=e['Statistics'];print('$n',e['Status']['State'],e['Status'].get('StateChangeReason',''),'engine_ms',st.get('EngineExecutionTimeInMillis'),'total_ms',st.get('TotalExecutionTimeInMillis'),'scanned_bytes',st.get('DataScannedInBytes'))"
done
