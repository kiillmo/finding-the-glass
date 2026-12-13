#!/bin/bash
# pack4.sh SCAN PKG_DIR LABELS_DIR MANIFEST INDEX_PKL POINTS_PARQUET -> s3://YOUR_BUCKET/dsan6000/input4/SCAN/{maps.tar,points.parquet/}
# same layout as the Dec 6 maps.tar: pkg/{transforms.json,depth,masks}, labels/, segment_manifest.json, index_eomt.pkl
set -euo pipefail
export AWS_PROFILE=${AWS_PROFILE:-default} AWS_REGION=us-east-2 AWS_PAGER=
S=$1; D=s3://YOUR_BUCKET/dsan6000/input4/$S; T=$(mktemp -d)
mkdir -p $T/pkg; ln -s $2/transforms.json $2/depth $2/masks $T/pkg/; ln -s $3 $T/labels; ln -s $4 $T/segment_manifest.json; ln -s $5 $T/index_eomt.pkl
tar -cLf - -C $T pkg labels segment_manifest.json index_eomt.pkl | aws s3 cp - $D/maps.tar --only-show-errors
aws s3 sync --only-show-errors $6 $D/points.parquet/
rm -rf $T; aws s3 ls --summarize --recursive $D/ | tail -2
