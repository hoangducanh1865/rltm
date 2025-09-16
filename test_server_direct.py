#!/usr/bin/env python3

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import federated_learning_pb2
import federated_learning_pb2_grpc
from src.federated.server import serve

if __name__ == '__main__':
    print("Starting server directly...")
    serve(2, 50051)
