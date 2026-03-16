"""
Simple script to train models - Just run this!
"""
import sys
import os

# Add backend to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'backend'))

# Now import and run
from train_model import main

if __name__ == "__main__":
    main()
