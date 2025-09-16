import argparse
import sys
import os
from src.networks.rltm import RLTM
from src.trainer.trainer import Trainer

def main():
    """Main function - original training mode"""
    model = RLTM()
    trainer = Trainer(model)
    trainer.fit()

def start_server(min_clients=2, port=50051):
    """Start federated learning server"""
    # Add current directory to path for pb2 imports
    current_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, current_dir)
    
    from src.federated.server import serve
    serve(min_clients, port)

def start_client(client_id, server_address='localhost:50051'):
    """Start federated learning client"""
    # Add current directory to path for pb2 imports
    current_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, current_dir)
    
    from src.federated.client import main as client_main
    client_main(client_id, server_address)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='RLTM Training - Standalone or Federated')
    
    # Federated learning arguments
    parser.add_argument('--min_clients', type=int, help='Start server with minimum number of clients')
    parser.add_argument('--id', type=int, help='Start client with specified ID')
    parser.add_argument('--server', type=str, default='localhost:50051', help='Server address for client')
    parser.add_argument('--port', type=int, default=50051, help='Port for server')
    
    args = parser.parse_args()
    
    if args.min_clients is not None:
        # Start server mode
        print(f"Starting federated learning server with minimum {args.min_clients} clients on port {args.port}")
        start_server(args.min_clients, args.port)
    elif args.id is not None:
        # Start client mode
        print(f"Starting federated learning client {args.id} connecting to {args.server}")
        start_client(args.id, args.server)
    else:
        # Original standalone training mode
        print("Starting standalone training")
        main()
