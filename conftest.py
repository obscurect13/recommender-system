import sys
import os

# Add project root to Python path so src/ and api/ are importable
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
