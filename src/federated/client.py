import grpc
import time
import logging
import torch
import sys
import os

# Add the root directory to sys.path to import the generated pb2 files
root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(root_dir)

import federated_learning_pb2
import federated_learning_pb2_grpc

from src.networks.rltm import RLTM
from src.trainer.federated_trainer import FederatedTrainer

logger = logging.getLogger(__name__)

class FederatedClient:
    def __init__(self, client_id, server_address='localhost:50051'):
        self.client_id = client_id
        self.server_address = server_address
        self.channel = grpc.insecure_channel(server_address)
        self.stub = federated_learning_pb2_grpc.FederatedLearningServiceStub(self.channel)
        self.model = None
        self.trainer = None
        
    def connect_to_server(self):
        """Register client with server"""
        try:
            request = federated_learning_pb2.RegisterRequest(client_id=self.client_id)
            response = self.stub.RegisterClient(request)
            
            logger.info(f"Client {self.client_id}: {response.message}")
            print(f"Client {self.client_id}: {response.message}")
            
            if response.ready_to_start:
                print("All clients connected. Training will start!")
                return True
            else:
                print("Waiting for other clients...")
                return self._wait_for_training_start()
                
        except grpc.RpcError as e:
            logger.error(f"Failed to connect to server: {e}")
            print(f"Failed to connect to server: {e}")
            return False
    
    def _wait_for_training_start(self):
        """Wait until all clients are ready"""
        while True:
            try:
                request = federated_learning_pb2.StatusRequest(client_id=self.client_id)
                response = self.stub.CheckTrainingStatus(request)
                
                if response.all_clients_ready:
                    print("All clients ready! Starting training...")
                    return True
                    
                time.sleep(2)  # Check every 2 seconds
                
            except grpc.RpcError as e:
                logger.error(f"Error checking status: {e}")
                time.sleep(5)
    
    def send_gradients(self, gradients, epoch, iteration):
        """Send gradients to server"""
        try:
            # Convert torch tensors to protobuf format
            gradient_protos = []
            for name, tensor in gradients.items():
                if tensor is not None:
                    grad_proto = federated_learning_pb2.ParameterGradient(
                        name=name,
                        values=tensor.flatten().tolist(),
                        shape=[int(s) for s in tensor.shape]  # Convert to list of ints
                    )
                    gradient_protos.append(grad_proto)
            
            request = federated_learning_pb2.GradientRequest(
                client_id=self.client_id,
                epoch=epoch,
                iteration=iteration,
                gradients=gradient_protos
            )
            
            response = self.stub.SendGradients(request)
            return response.success, response.all_gradients_received
            
        except grpc.RpcError as e:
            logger.error(f"Error sending gradients: {e}")
            return False, False
    
    def get_aggregated_gradients(self, epoch, iteration, max_retries=60):
        """Get aggregated gradients from server"""
        for retry in range(max_retries):
            try:
                request = federated_learning_pb2.AggregatedGradientRequest(
                    client_id=self.client_id,
                    epoch=epoch,
                    iteration=iteration
                )
                
                response = self.stub.GetAggregatedGradients(request)
                
                if response.success and response.ready:
                    # Convert protobuf gradients back to torch tensors
                    gradients = {}
                    for grad_proto in response.aggregated_gradients:
                        tensor = torch.tensor(grad_proto.values).reshape([int(s) for s in grad_proto.shape])
                        gradients[grad_proto.name] = tensor
                    
                    return gradients
                
                # Wait a bit before retrying (increased wait time for synchronization)
                time.sleep(2)  # Increased from 1 to 2 seconds
                
            except grpc.RpcError as e:
                logger.error(f"Error getting aggregated gradients: {e}")
                time.sleep(2)
        
        logger.error(f"Failed to get aggregated gradients after {max_retries} retries")
        return None
    
    def initialize_model(self):
        """Initialize the RLTM model and trainer"""
        self.model = RLTM()
        self.trainer = FederatedTrainer(self.model, self)
    
    def start_training(self):
        """Start federated training"""
        if not self.connect_to_server():
            return
        
        print(f"Client {self.client_id}: Initializing model...")
        self.initialize_model()
        
        print(f"Client {self.client_id}: Starting training...")
        self.trainer.fit()
    
    def close(self):
        """Close the gRPC channel"""
        self.channel.close()

def main(client_id, server_address='localhost:50051'):
    """Main function to start a federated client"""
    logging.basicConfig(level=logging.INFO)
    
    client = FederatedClient(client_id, server_address)
    
    try:
        client.start_training()
    except KeyboardInterrupt:
        print(f"\nClient {client_id} shutting down...")
    finally:
        client.close()

if __name__ == '__main__':
    if len(sys.argv) != 2:
        print("Usage: python client.py <client_id>")
        sys.exit(1)
    
    client_id = int(sys.argv[1])
    main(client_id)
