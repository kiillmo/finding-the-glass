#!/bin/bash
# every node: Python 3.11 with the laptop's package versions, then per scan a local copy of the depth maps,
# masks, labels, poses and index under /mnt/dsan/<scan>/ (same layout as the Dec 6 single-scan run), numba warmed per scan.
set -euxo pipefail
S=s3://YOUR_BUCKET/dsan6000
sudo dnf install -y python3.11 python3.11-pip
sudo python3.11 -m pip install --no-cache-dir numpy==1.26.4 pandas==3.0.6 pyarrow==25.0.1 numba==0.68.1 pillow==13.0.0
sudo mkdir -p /mnt/dsan; sudo chown -R hadoop:hadoop /mnt/dsan
for s in apt a3 a8 b7; do
  mkdir -p /mnt/dsan/$s/nbcache; cd /mnt/dsan/$s
  [ $s = apt ] || for i in $(seq 1 120); do aws s3 ls $S/input4/$s/maps.tar >/dev/null && break; sleep 30; done   # wait for the laptop upload
  if [ $s = apt ]; then aws s3 cp $S/input/maps.tar - | tar xf -; else aws s3 cp $S/input4/$s/maps.tar - | tar xf -; fi
  aws s3 cp $S/code4/kernel.py . ; aws s3 cp $S/code4/warm4.py .
  python3.11 warm4.py /mnt/dsan/$s/
done
chmod -R a+rwX /mnt/dsan
