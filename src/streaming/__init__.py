"""
Streaming module for hate speech detection pipeline
"""

from .kinesis_producer import KinesisProducer

__all__ = ['KinesisProducer']
