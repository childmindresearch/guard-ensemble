from typing import TYPE_CHECKING

import boto3

if TYPE_CHECKING:
    from types_boto3_dynamodb.service_resource import DynamoDBServiceResource, Table

## Client


def create_dynamodb() -> DynamoDBServiceResource:
    return boto3.resource("dynamodb", region_name="us-east-1")


def get_table(name: str, dynamodb: DynamoDBServiceResource | None = None) -> Table:
    return (dynamodb or create_dynamodb()).Table(name)
