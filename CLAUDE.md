# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

MLX is an array framework for machine learning on Apple silicon, developed by Apple machine learning research. It features familiar NumPy-like APIs, composable function transformations, lazy computation, dynamic graph construction, multi-device support (CPU/GPU), and unified memory.

## Architecture

MLX is a multi-language framework with:

- **Core C++ Library**: Located in `mlx/` directory with modular backend architecture
- **Python Bindings**: Located in `python/` with nanobind-based bindings in `python/src/`
- **Backend System**: Pluggable backends in `mlx/backend/`:
  - `metal/` - Apple Metal GPU backend (primary)
  - `cpu/` - CPU backend with Accelerate framework support
  - `cuda/` - NVIDIA CUDA backend (optional)
  - `common/` - Shared backend utilities

### Key Components

- **Array System**: `mlx/array.h|cpp` - Core array abstraction with lazy evaluation
- **Operations**: `mlx/ops.h|cpp` - Mathematical operations and primitives
- **Transforms**: `mlx/transforms.h|cpp` - Automatic differentiation, vectorization, compilation
- **Device Management**: `mlx/device.h|cpp` - Multi-device execution and memory management
- **Neural Networks**: `python/mlx/nn/` - High-level PyTorch-like API

## Development Commands

### Building from Source

**Python development install:**
```bash
pip install -e .
```

**CMake build (C++ only):**
```bash
mkdir build && cd build
cmake .. -DMLX_BUILD_TESTS=ON -DMLX_BUILD_EXAMPLES=ON
make -j
```

**Common CMake options:**
- `-DMLX_BUILD_METAL=ON/OFF` - Enable/disable Metal backend
- `-DMLX_BUILD_CUDA=ON/OFF` - Enable/disable CUDA backend  
- `-DMLX_BUILD_PYTHON_BINDINGS=ON/OFF` - Build Python bindings
- `-DMLX_BUILD_TESTS=ON/OFF` - Build C++ tests
- `-DMLX_BUILD_BENCHMARKS=ON/OFF` - Build benchmarks

### Testing

**Python tests:**
```bash
python -m pytest python/tests/ -v
```

**Run specific test:**
```bash
python -m pytest python/tests/test_ops.py::TestOps::test_add -v
```

**C++ tests (after CMake build):**
```bash
cd build
ctest --verbose
```

**Distributed tests:**
```bash
python -m pytest python/tests/mlx_distributed_tests.py -v
```

### Code Quality

**Install pre-commit hooks:**
```bash
pip install pre-commit
pre-commit install
```

**Manual formatting:**
```bash
# Python
black file.py

# C++
clang-format -i file.cpp

# All files
pre-commit run --all-files
```

**Formatters used:**
- Python: black + isort
- C++: clang-format
- CMake: cmake-format

### Documentation

**Build docs:**
```bash
cd docs
make html
```

Documentation uses Sphinx and is located in `docs/src/`.

## Key Development Patterns

### Array Creation and Operations

Arrays use lazy evaluation - computations are deferred until `mx.eval()` is called. All operations return unevaluated arrays by default.

### Backend Dispatch

Operations automatically dispatch to the appropriate backend (Metal/CPU/CUDA) based on array device placement. The unified memory model allows arrays to be accessed from any device without explicit transfers.

### Transform System

MLX provides composable transforms:
- `mx.grad()` - Automatic differentiation
- `mx.vmap()` - Vectorization 
- `mx.compile()` - Graph optimization and fusion

### Extension Points

- **Custom Operations**: Add new ops in `mlx/ops.cpp` with backend implementations
- **Python Bindings**: Extend in `python/src/mlx.cpp` using nanobind
- **Metal Kernels**: Add custom kernels in `mlx/backend/metal/kernels/`

## Common Pitfalls

- Remember to call `mx.eval()` to materialize lazy computations
- Device placement is sticky - arrays stay on their original device unless explicitly moved
- Metal backend requires macOS SDK >= 14.0
- CUDA support is optional and requires separate installation

## File Patterns

- Tests: `python/tests/test_*.py` for Python, `tests/*_tests.cpp` for C++
- Examples: `examples/python/` and `examples/cpp/`
- Benchmarks: `benchmarks/python/` and `benchmarks/cpp/`
- Metal kernels: `mlx/backend/metal/kernels/*.metal`