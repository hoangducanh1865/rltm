import grpc
from concurrent import futures
import threading
import time
import logging
import torch
import numpy as np
import sys
import os
from collections import defaultdict

# Add root directory to sys.path for importing pb2 files
root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(root_dir)

import federated_learning_pb2
import federated_learning_pb2_grpc

logger = logging.getLogger(__name__)

class FederatedLearningServer(federated_learning_pb2_grpc.FederatedLearningServiceServicer):
    def __init__(self, min_clients=2):
        self.min_clients = min_clients
        self.registered_clients = set()
        self.client_gradients = defaultdict(dict)  # {(epoch, iteration): {client_id: gradients}}
        self.aggregated_gradients = {}  # {(epoch, iteration): aggregated_gradients}
        self.lock = threading.Lock()
        self.ready_to_start = False
        self.current_epoch = 0
        self.current_iteration = 0
        
    def RegisterClient(self, request, context):
        """Register a client with the server"""
        with self.lock:
            self.registered_clients.add(request.client_id)
            logger.info(f"Client {request.client_id} registered. Total clients: {len(self.registered_clients)}")
            
            if len(self.registered_clients) >= self.min_clients:
                self.ready_to_start = True
                message = f"Client {request.client_id} registered successfully. Ready to start training!"
            else:
                needed = self.min_clients - len(self.registered_clients)
                message = f"Client {request.client_id} registered. Waiting for {needed} more clients."
                
        return federated_learning_pb2.RegisterResponse(
            success=True,
            message=message,
            ready_to_start=self.ready_to_start
        )
    
    def SendGradients(self, request, context):
        """Receive gradients from a client"""
        with self.lock:
            if not self.ready_to_start:
                return federated_learning_pb2.GradientResponse(
                    success=False,
                    message="Server not ready for training",
                    all_gradients_received=False
                )
            
            key = (request.epoch, request.iteration)
            
            # Convert gradients to torch tensors
            gradients = {}
            for grad in request.gradients:
                tensor_data = torch.tensor(grad.values).reshape([int(s) for s in grad.shape])
                gradients[grad.name] = tensor_data
            
            # Store gradients
            self.client_gradients[key][request.client_id] = gradients
            
            logger.info(f"Received gradients from client {request.client_id} for epoch {request.epoch}, iter {request.iteration} ({len(self.client_gradients[key])}/{self.min_clients} clients)")
            
            # Check if all clients have sent gradients
            all_received = len(self.client_gradients[key]) >= self.min_clients
            
            if all_received:
                # Aggregate gradients
                self._aggregate_gradients(key)
                logger.info(f"All gradients received and aggregated for epoch {request.epoch}, iter {request.iteration}")
            
            return federated_learning_pb2.GradientResponse(
                success=True,
                message="Gradients received successfully",
                all_gradients_received=all_received
            )
    
    def GetAggregatedGradients(self, request, context):
        """Send aggregated gradients to client"""
        key = (request.epoch, request.iteration)
        
        # Wait for aggregated gradients to be ready
        max_wait_time = 120  # 2 minutes maximum wait
        wait_time = 0
        
        while wait_time < max_wait_time:
            with self.lock:
                if key in self.aggregated_gradients:
                    # Convert torch tensors back to protobuf format
                    aggregated_grads = []
                    for name, tensor in self.aggregated_gradients[key].items():
                        grad_proto = federated_learning_pb2.ParameterGradient(
                            name=name,
                            values=tensor.flatten().tolist(),
                            shape=[int(s) for s in tensor.shape]  # Convert to list of ints
                        )
                        aggregated_grads.append(grad_proto)
                    
                    return federated_learning_pb2.AggregatedGradientResponse(
                        success=True,
                        aggregated_gradients=aggregated_grads,
                        ready=True
                    )
            
            # Wait and check again
            time.sleep(1)
            wait_time += 1
        
        # Timeout
        return federated_learning_pb2.AggregatedGradientResponse(
            success=False,
            aggregated_gradients=[],
            ready=False
        )
    
    def CheckTrainingStatus(self, request, context):
        """Check training status"""
        return federated_learning_pb2.StatusResponse(
            training_active=self.ready_to_start,
            current_epoch=self.current_epoch,
            current_iteration=self.current_iteration,
            all_clients_ready=len(self.registered_clients) >= self.min_clients
        )
    
    def _aggregate_gradients(self, key):
        """Aggregate gradients from all clients (average)"""
        client_grads = self.client_gradients[key]
        
        if len(client_grads) == 0:
            return
        
        # Get parameter names from first client
        first_client_id = list(client_grads.keys())[0]
        param_names = client_grads[first_client_id].keys()
        
        aggregated = {}
        for param_name in param_names:
            # Stack gradients from all clients
            gradients_list = [client_grads[client_id][param_name] for client_id in client_grads.keys()]
            stacked_grads = torch.stack(gradients_list)
            
            # Average the gradients
            avg_grad = torch.mean(stacked_grads, dim=0)
            aggregated[param_name] = avg_grad
        
        self.aggregated_gradients[key] = aggregated

def serve(min_clients=2, port=50051):
    """Start the gRPC server"""
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=10))
    federated_learning_pb2_grpc.add_FederatedLearningServiceServicer_to_server(
        FederatedLearningServer(min_clients), server
    )
    
    listen_addr = f'[::]:{port}'
    server.add_insecure_port(listen_addr)
    server.start()
    
    logger.info(f"Server started on port {port}, waiting for {min_clients} clients")
    print(f"Federated Learning Server started on port {port}")
    print(f"Waiting for {min_clients} clients to connect...")
    
    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        logger.info("Server shutting down...")
        server.stop(0)

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    serve()
