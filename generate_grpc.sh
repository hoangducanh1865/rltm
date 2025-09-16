#!/bin/bash

# Script to generate gRPC Python files from proto file
echo "Generating gRPC Python files..."

# Activate virtual environment if it exists
if [ -d "venv" ]; then
    echo "Activating virtual environment..."
    source venv/bin/activate
fi

# Generate Python files from proto
python -m grpc_tools.protoc \
    --python_out=. \
    --grpc_python_out=. \
    --proto_path=. \
    federated_learning.proto

echo "gRPC Python files generated successfully!"
echo "Files created:"
echo "  - federated_learning_pb2.py"
echo "  - federated_learning_pb2_grpc.py"
