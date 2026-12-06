#!/usr/bin/env bash

# !! DEVBOX ONLY !!
#
# - Sync HuggingFace from EBS -> NVMe temporary storage - increases model load
#   times as an EC2 instance's NVMe storage bandwidth is far greater than a
#   long-lived EBS volume
# - Wipe old kernel sockets in the /tmp/svim-k temp dir, reset permissions
#

set -eou pipefail

# SRC=$(docker volume inspect hf-cache --format '{{ .Mountpoint }}')

echo "Bootstrap will:"
echo "- wipe: /tmp/svim-k -> /tmp/svim-k (new)"
echo
echo "Enter 'yes' to continue"

read -rp "> " reply

if [ "$reply" != "yes" ]; then
  exit
fi

sudo rm -rf /tmp/svim-k && mkdir /tmp/svim-k

echo "> Wiped /tmp/svim-k"

# mkdir -p /opt/dlami/nvme/models
#
# sudo chown -R "$(id -u):$(id -g)" /opt/dlami/nvme/models
#
# s5cmd sync 's3://devbox-hf-cache/models/*' /opt/dlami/nvme/models/
#
# echo "> Synced /opt/dlami/nvme/hf-cache and assigned ownership"
