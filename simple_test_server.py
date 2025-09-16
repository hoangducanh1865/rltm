#!/usr/bin/env python3

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import grpc
from concurrent import futures
import logging

import federated_learning_pb2
import federated_learning_pb2_grpc

# Simple test server
class TestServer(federated_learning_pb2_grpc.FederatedLearningServiceServicer):
    def RegisterClient(self, request, context):
        print(f"Received registration from client {request.client_id}")
        return federated_learning_pb2.RegisterResponse(
            success=True,
            message=f"Client {request.client_id} registered successfully",
            ready_to_start=True
        )

def main():
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=10))
    federated_learning_pb2_grpc.add_FederatedLearningServiceServicer_to_server(
        TestServer(), server
    )
    
    listen_addr = '[::]:50051'
    server.add_insecure_port(listen_addr)
    server.start()
    
    print("Test server started on port 50051")
    
    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        server.stop(0)

if __name__ == '__main__':
    main()
