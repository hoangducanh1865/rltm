#!/usr/bin/env python3

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import grpc
import test_pb2
import test_pb2_grpc

def test_client():
    channel = grpc.insecure_channel('localhost:50051')
    stub = test_pb2_grpc.TestServiceStub(channel)
    
    try:
        request = test_pb2.HelloRequest(name="World")
        response = stub.SayHello(request)
        print(f"Response: {response.message}")
    except Exception as e:
        print(f"Error: {e}")
    
    channel.close()

if __name__ == '__main__':
    test_client()
