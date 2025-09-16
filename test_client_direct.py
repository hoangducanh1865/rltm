#!/usr/bin/env python3

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import grpc
import federated_learning_pb2
import federated_learning_pb2_grpc

def test_client():
    channel = grpc.insecure_channel('localhost:50051')
    stub = federated_learning_pb2_grpc.FederatedLearningServiceStub(channel)
    
    try:
        request = federated_learning_pb2.RegisterRequest(client_id=1)
        response = stub.RegisterClient(request)
        print(f"Registration response: {response}")
    except Exception as e:
        print(f"Error: {e}")
    
    channel.close()

if __name__ == '__main__':
    test_client()
