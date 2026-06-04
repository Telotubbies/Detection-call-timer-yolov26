#!/usr/bin/env python3
"""GPU Diagnostic Script for RTX 3080 Ti"""

import sys

print("=" * 60)
print("GPU DIAGNOSTIC CHECK")
print("=" * 60)

# 1. Check PyTorch installation
print("\n[1] PyTorch Installation")
try:
    import torch
    print(f"✅ PyTorch version: {torch.__version__}")
except ImportError as e:
    print(f"❌ PyTorch not found: {e}")
    sys.exit(1)

# 2. Check CUDA availability
print("\n[2] CUDA Availability")
cuda_available = torch.cuda.is_available()
print(f"{'✅' if cuda_available else '❌'} CUDA available: {cuda_available}")

if cuda_available:
    print(f"✅ CUDA version: {torch.version.cuda}")
    print(f"✅ cuDNN version: {torch.backends.cudnn.version()}")
    print(f"✅ Device count: {torch.cuda.device_count()}")
else:
    print("\n⚠️  CUDA NOT AVAILABLE - Checking reasons...")
    
    # Check if PyTorch was built with CUDA
    print(f"\n[3] PyTorch Build Info")
    print(f"Built with CUDA: {torch.version.cuda is not None}")
    print(f"CUDA runtime version: {torch.version.cuda}")
    
    # Check CUDA library paths
    print(f"\n[4] CUDA Library Check")
    import os
    ld_path = os.environ.get('LD_LIBRARY_PATH', 'Not set')
    print(f"LD_LIBRARY_PATH: {ld_path}")
    
    # Check for NVIDIA driver
    print(f"\n[5] NVIDIA Driver Check")
    import subprocess
    try:
        result = subprocess.run(['nvidia-smi'], capture_output=True, text=True)
        if result.returncode == 0:
            print("✅ nvidia-smi works:")
            print(result.stdout[:500])
        else:
            print(f"❌ nvidia-smi failed: {result.stderr}")
    except FileNotFoundError:
        print("❌ nvidia-smi not found - NVIDIA driver not installed")
    
    sys.exit(1)

# 3. GPU Details
print("\n[3] GPU Information")
for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    print(f"\nGPU {i}: {torch.cuda.get_device_name(i)}")
    print(f"  Compute Capability: {props.major}.{props.minor}")
    print(f"  Total Memory: {props.total_memory / 1e9:.2f} GB")
    print(f"  Multi Processors: {props.multi_processor_count}")

# 4. Test GPU tensor operation
print("\n[4] GPU Tensor Test")
try:
    device = torch.device("cuda:0")
    x = torch.randn(1000, 1000, device=device)
    y = torch.randn(1000, 1000, device=device)
    z = torch.matmul(x, y)
    print(f"✅ GPU tensor operation successful")
    print(f"   Result shape: {z.shape}")
    print(f"   Device: {z.device}")
    
    # Memory check
    allocated = torch.cuda.memory_allocated(0) / 1e6
    reserved = torch.cuda.memory_reserved(0) / 1e6
    print(f"   Memory allocated: {allocated:.2f} MB")
    print(f"   Memory reserved: {reserved:.2f} MB")
except Exception as e:
    print(f"❌ GPU tensor operation failed: {e}")
    sys.exit(1)

print("\n" + "=" * 60)
print("✅ ALL CHECKS PASSED - GPU IS READY")
print("=" * 60)
