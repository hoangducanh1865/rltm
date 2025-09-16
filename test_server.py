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
        return test_pb2.HelloResponse(message=f"Hello {request.name}!")

def main():
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=10))
    test_pb2_grpc.add_TestServiceServicer_to_server(TestServer(), server)
    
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
