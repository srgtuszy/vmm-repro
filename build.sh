#!/usr/bin/env bash
set -euo pipefail

# Find hipcc
HIPCC=$(which hipcc || echo "/opt/rocm/bin/hipcc")

if [ ! -x "$HIPCC" ]; then
    echo "Error: hipcc not found. Make sure ROCm is installed and in your PATH." >&2
    exit 1
fi

echo "Compiling with $HIPCC..."
"$HIPCC" -O3 -std=c++17 main.cpp -o vmm_reproducer
echo "Done! Run ./vmm_reproducer to test."
