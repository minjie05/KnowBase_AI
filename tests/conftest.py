"""
Pytest configuration for the tests directory.

This file ensures that the knowledge package can be properly imported
by adding the shopkeeper_brain directory to sys.path.
"""

import sys
from pathlib import Path

# Add shopkeeper_brain directory to path so 'knowledge' imports work
shopkeeper_brain_path = Path(__file__).parent.parent / "shopkeeper_brain"
if str(shopkeeper_brain_path) not in sys.path:
    sys.path.insert(0, str(shopkeeper_brain_path))
