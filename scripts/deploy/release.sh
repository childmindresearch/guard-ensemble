#!/usr/bin/env bash

set -euo pipefail

AWS_REGION=us-east-1
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
ECR="$ACCOUNT.dkr.ecr.$AWS_REGION.amazonaws.com"
REPO=guard-ensemble/pipeline
TAG=$(git rev-parse --short HEAD)

aws ecr get-login-password | docker login --username AWS --password-stdin "$ECR"

docker build -t "guard-ensemble" .
docker tag "guard-ensemble:latest" "$ECR/$REPO:$TAG"

docker push "$ECR/$REPO:$TAG"

echo "$ECR/$REPO:$TAG"
