#!/usr/bin/env bash

set -euo pipefail

if ! output=$(git status --porcelain) || [ -n "$output" ]; then
  echo "[ERROR]: Git found uncommitted changes - unable to deploy"
  exit 1
fi

docker build -t "guard-ensemble" .

if [ "${1:-}" != "push" ]; then
  echo "[INFO]: Built local image. Tag and publish to ECR with 'push' command:"
  echo ""
  echo "          ./scripts/deploy/release.sh push"
  exit 0
fi

AWS_REGION=us-east-1
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
ECR="$ACCOUNT.dkr.ecr.$AWS_REGION.amazonaws.com"
REPO=guard-ensemble/pipeline
TAG=$(git rev-parse --short HEAD)

aws ecr get-login-password | docker login --username AWS --password-stdin "$ECR"
docker tag "guard-ensemble:latest" "$ECR/$REPO:$TAG"

docker push "$ECR/$REPO:$TAG"

echo "$ECR/$REPO:$TAG"
