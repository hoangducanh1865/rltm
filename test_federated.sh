#!/bin/bash

# Script to test federated learning system
echo "Testing Federated Learning System"
echo "================================="

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

echo ""
echo "Federated Learning System Setup Complete!"
echo ""
echo "Instructions for testing:"
echo "1. First, run the server: source venv/bin/activate && python main.py --min_clients 2"
echo "2. Then, run client 1 in another terminal: source venv/bin/activate && python main.py --id 1"
echo "3. Finally, run client 2 in another terminal: source venv/bin/activate && python main.py --id 2"
echo ""
echo "Copy and paste these commands in separate terminal windows:"
echo ""
echo "Terminal 1 (Server):"
echo "cd $(pwd) && source venv/bin/activate && python main.py --min_clients 2"
echo ""
echo "Terminal 2 (Client 1):"
echo "cd $(pwd) && source venv/bin/activate && python main.py --id 1"
echo ""
echo "Terminal 3 (Client 2):"
echo "cd $(pwd) && source venv/bin/activate && python main.py --id 2"
echo ""
echo "For standalone mode (original):"
echo "cd $(pwd) && source venv/bin/activate && python main.py"
echo ""
echo "System Features:"
echo "- Server waits for minimum number of clients before starting"
echo "- Each client trains on the same dataset with federated learning"
echo "- Gradients are shared and averaged across clients each iteration"
echo "- Compatible with the existing RLTM model and configuration"
