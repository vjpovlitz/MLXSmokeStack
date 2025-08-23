#!/usr/bin/env python3
# Copyright © 2024 MLX Vision Contributors

"""
MLX Vision Setup Script

Setup script for MLX Vision - Computer vision extensions for MLX.
Optimized for Apple Silicon with Metal acceleration.
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read the README file
this_directory = Path(__file__).parent
long_description = (this_directory / "README.md").read_text()

# Read requirements
def read_requirements(filename):
    """Read requirements from file."""
    req_file = this_directory / filename
    if req_file.exists():
        with open(req_file, 'r') as f:
            return [line.strip() for line in f if line.strip() and not line.startswith('#')]
    return []

# Core requirements
install_requires = [
    "mlx>=0.12.0",  # Core MLX framework
    "numpy>=1.21.0",
    "pillow>=8.0.0",  # Image processing
    "pyyaml>=5.4.0",  # YAML configuration
    "tqdm>=4.60.0",  # Progress bars
]

# Optional requirements
extras_require = {
    "roboflow": [
        "roboflow>=1.0.0",  # Roboflow integration
        "requests>=2.25.0",
    ],
    "dev": [
        "black>=22.0.0",  # Code formatting
        "flake8>=4.0.0",  # Linting
        "pytest>=7.0.0",  # Testing framework
        "pytest-cov>=3.0.0",  # Coverage testing
        "pre-commit>=2.15.0",  # Pre-commit hooks
    ],
    "docs": [
        "sphinx>=4.0.0",  # Documentation
        "sphinx-rtd-theme>=1.0.0",
        "myst-parser>=0.17.0",  # Markdown support
    ],
    "benchmarks": [
        "psutil>=5.8.0",  # System monitoring
        "matplotlib>=3.5.0",  # Plotting
        "seaborn>=0.11.0",  # Statistical plotting
    ],
}

# All optional requirements
extras_require["all"] = list(set(
    sum(extras_require.values(), [])
))

setup(
    # Package metadata
    name="mlx-vision",
    version="0.1.0",
    description="Computer vision extensions for MLX, optimized for Apple Silicon",
    long_description=long_description,
    long_description_content_type="text/markdown",
    
    # Author information
    author="MLX Vision Contributors", 
    author_email="mlx-vision@example.com",
    maintainer="MLX Vision Team",
    maintainer_email="mlx-vision@example.com",
    
    # URLs
    url="https://github.com/ml-explore/mlx-vision",
    project_urls={
        "Documentation": "https://ml-explore.github.io/mlx-vision",
        "Source": "https://github.com/ml-explore/mlx-vision",
        "Tracker": "https://github.com/ml-explore/mlx-vision/issues",
    },
    
    # Package configuration
    packages=find_packages(exclude=["tests", "tests.*", "examples", "examples.*"]),
    python_requires=">=3.9",
    
    # Dependencies
    install_requires=install_requires,
    extras_require=extras_require,
    
    # Package data
    package_data={
        "mlx_vision": [
            "py.typed",  # Type hints marker
        ],
    },
    include_package_data=True,
    
    # Entry points
    entry_points={
        "console_scripts": [
            "mlx-vision=mlx_vision.cli:main",  # Future CLI interface
        ],
    },
    
    # Classification
    classifiers=[
        # Development Status
        "Development Status :: 4 - Beta",
        
        # Intended Audience
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Intended Audience :: Education",
        
        # License
        "License :: OSI Approved :: MIT License",
        
        # Programming Language
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        
        # Operating System
        "Operating System :: MacOS",
        "Operating System :: MacOS :: MacOS X",
        
        # Topic
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Image Processing",
        "Topic :: Software Development :: Libraries :: Python Modules",
        "Topic :: Multimedia :: Graphics :: Graphics Conversion",
        
        # Framework
        "Framework :: MLX",
        "Framework :: Apple :: Metal",
        
        # Typing
        "Typing :: Typed",
    ],
    
    # Keywords for discoverability
    keywords=[
        "computer-vision", "object-detection", "machine-learning", 
        "apple-silicon", "metal", "mlx", "yolo", "roboflow",
        "deep-learning", "neural-networks", "gpu-acceleration"
    ],
    
    # License
    license="MIT",
    
    # Zip safety
    zip_safe=False,
    
    # Additional metadata
    platforms=["Darwin"],  # macOS only for now
    
    # Test configuration
    test_suite="tests",
    tests_require=extras_require["dev"],
)


# Post-installation message
def print_installation_success():
    """Print success message after installation."""
    print("\n" + "="*60)
    print("🎉 MLX Vision installed successfully!")
    print("="*60)
    print("Computer vision extensions for MLX")
    print("Optimized for Apple Silicon with Metal acceleration")
    print("")
    print("Quick start:")
    print("  import mlx_vision as mv")
    print("  model = mv.models.YOLOv8(num_classes=80)")
    print("")
    print("Examples:")
    print("  python -m mlx_vision.examples.yolo_detection")
    print("  python -m mlx_vision.examples.roboflow_integration")
    print("")
    print("Documentation: https://ml-explore.github.io/mlx-vision")
    print("="*60)


if __name__ == "__main__":
    # Run setup and print success message
    setup()
    print_installation_success()