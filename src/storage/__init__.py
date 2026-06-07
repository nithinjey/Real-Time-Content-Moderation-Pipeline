"""
Storage module for DynamoDB operations
"""

from .dynamo_writer import DynamoDBWriter, create_table

__all__ = ['DynamoDBWriter', 'create_table']
