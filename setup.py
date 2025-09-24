"""
Setup script for the Trash Detection project.
This script helps with initial project setup and dependency installation.
"""

import os
import sys
import subprocess
import argparse
from pathlib import Path

def run_command(command, description):
    """Run a command and handle errors."""
    print(f"\n{'='*50}")
    print(f"🔄 {description}")
    print(f"{'='*50}")
    
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print("✅ Success!")
        if result.stdout:
            print(result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error: {e}")
        if e.stderr:
            print(f"Error output: {e.stderr}")
        return False

def create_directories():
    """Create necessary project directories."""
    print("\n📁 Creating project directories...")
    
    directories = [
        "data",
        "models", 
        "checkpoints",
        "outputs",
        "logs"
    ]
    
    for dir_name in directories:
        dir_path = Path(dir_name)
        dir_path.mkdir(exist_ok=True)
        print(f"✅ Created directory: {dir_name}")

def install_dependencies():
    """Install Python dependencies."""
    print("\n📦 Installing dependencies...")
    
    # Check if requirements.txt exists
    if not Path("requirements.txt").exists():
        print("❌ requirements.txt not found!")
        return False
    
    # Install dependencies
    return run_command(
        f"{sys.executable} -m pip install -r requirements.txt",
        "Installing Python dependencies"
    )

def check_gpu():
    """Check if CUDA is available."""
    print("\n🖥️ Checking GPU availability...")
    
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_count = torch.cuda.device_count()
            print(f"✅ CUDA available!")
            print(f"   GPU: {gpu_name}")
            print(f"   Count: {gpu_count}")
            return True
        else:
            print("⚠️ CUDA not available - will use CPU")
            return False
    except ImportError:
        print("⚠️ PyTorch not installed yet")
        return False

def download_dataset():
    """Download the dataset to test the setup."""
    print("\n📊 Testing dataset download...")
    
    test_script = """
import sys
try:
    from datasets import load_dataset
    print("Downloading dataset...")
    dataset = load_dataset("mrdbourke/trashify_manual_labelled_images", split="train[:10]")
    print(f"✅ Dataset loaded successfully! Samples: {len(dataset)}")
    print(f"✅ Features: {list(dataset.features.keys())}")
except Exception as e:
    print(f"❌ Error loading dataset: {e}")
    sys.exit(1)
"""
    
    return run_command(
        f"{sys.executable} -c \"{test_script}\"",
        "Testing dataset download"
    )

def main():
    """Main setup function."""
    parser = argparse.ArgumentParser(description="Setup Trash Detection Project")
    parser.add_argument(
        "--skip-install",
        action="store_true",
        help="Skip dependency installation"
    )
    parser.add_argument(
        "--test-dataset",
        action="store_true", 
        help="Test dataset download"
    )
    
    args = parser.parse_args()
    
    print("🚀 Trash Detection Project Setup")
    print("=" * 50)
    
    # Create directories
    create_directories()
    
    # Install dependencies
    if not args.skip_install:
        if not install_dependencies():
            print("\n❌ Setup failed during dependency installation")
            sys.exit(1)
    
    # Check GPU
    check_gpu()
    
    # Test dataset download
    if args.test_dataset:
        if not download_dataset():
            print("\n❌ Setup failed during dataset test")
            sys.exit(1)
    
    print("\n" + "=" * 50)
    print("🎉 Setup completed successfully!")
    print("=" * 50)
    
    print("\n📋 Next steps:")
    print("1. Run training:     python train.py")
    print("2. Run evaluation:   python test.py --model_path checkpoints/best_model.pt")
    print("3. Launch demo app:  python app.py --model_path checkpoints/best_model.pt")
    
    print("\n📚 For more information, see README.md")

if __name__ == "__main__":
    main()
