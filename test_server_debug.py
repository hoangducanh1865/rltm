#!/usr/bin/env python3

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import grpc
from concurrent import futures
import test_pb2
import test_pb2_grpc

class TestServer(test_pb2_grpc.TestServiceServicer):
    def SayHello(self, request, context):
        print(f"Received request: {request.name}")
        return test_pb2.HelloResponse(message=f"Hello {request.name}!")

def main():
    # Create server
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=10))
    
    # Add servicer to server
    test_service = TestServer()
    test_pb2_grpc.add_TestServiceServicer_to_server(test_service, server)
    
    # Add port
    listen_addr = '[::]:50051'
    server.add_insecure_port(listen_addr)
    
    # Start server
    server.start()
    print("Test server started on port 50051")
    print("Server reflection enabled")
    
    # Keep server running
    try:
        import time
        while True:
            time.sleep(60)
    except KeyboardInterrupt:
        print("Shutting down server...")
        server.stop(0)

if __name__ == '__main__':
    main()
