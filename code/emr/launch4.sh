#!/bin/bash
# one cluster, core group resized 2 -> 4 -> 8 (m5.2xlarge spot at on-demand cap). Ends itself after 30 idle minutes.
export AWS_PROFILE=${AWS_PROFILE:-default} AWS_REGION=us-east-2 AWS_PAGER=
EBS='{"EbsBlockDeviceConfigs":[{"VolumeSpecification":{"VolumeType":"gp3","SizeInGB":128},"VolumesPerInstance":1}]}'
aws emr create-cluster --name dsan6000-fusion-4scans --release-label emr-7.14.0 --applications Name=Spark Name=Hadoop \
 --service-role EMR_DefaultRole --ec2-attributes InstanceProfile=EMR_EC2_DefaultRole,SubnetId=${1:?pass a subnet id} \
 --instance-groups "[{\"Name\":\"master\",\"InstanceGroupType\":\"MASTER\",\"InstanceCount\":1,\"InstanceType\":\"m5.xlarge\",\"EbsConfiguration\":$EBS},{\"Name\":\"core\",\"InstanceGroupType\":\"CORE\",\"InstanceCount\":2,\"InstanceType\":\"m5.2xlarge\",\"EbsConfiguration\":$EBS}]" \
 --bootstrap-actions Path=s3://YOUR_BUCKET/dsan6000/code4/bootstrap4.sh,Name=python-and-maps-4scans \
 --configurations '[{"Classification":"spark-env","Configurations":[{"Classification":"export","Properties":{"PYSPARK_PYTHON":"/usr/bin/python3.11","PYSPARK_DRIVER_PYTHON":"/usr/bin/python3.11"}}]},{"Classification":"spark-defaults","Properties":{"spark.dynamicAllocation.enabled":"false","spark.eventLog.enabled":"true","spark.eventLog.dir":"s3://YOUR_BUCKET/dsan6000/results4/events/","spark.eventLog.rolling.enabled":"false"}}]' \
 --auto-termination-policy IdleTimeout=1800 --no-termination-protected --tags project=dsan6000 \
 --log-uri s3://YOUR_BUCKET/dsan6000/logs4/ --query ClusterId --output text
