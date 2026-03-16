"""
Simple script to start the API server - Just run this!
"""
import sys
import os

# Add backend to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'backend'))

# Now import and run
from app import main

if __name__ == "__main__":
    main()
