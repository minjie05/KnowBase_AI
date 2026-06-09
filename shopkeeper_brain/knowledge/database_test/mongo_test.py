import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from knowledge.utils.mongo_util import get_history_mongo_tool

def test_mongo_connection():
    print("Testing MongoDB connection...")
    
    try:
        mongo_tool = get_history_mongo_tool()
        
        # Test ping
        result = mongo_tool.command("ping")
        print(f"Ping result: {result}")
        
        # List collections
        collections = mongo_tool.list_collection_names()
        print(f"Collections: {collections}")
        
        print("\nMongoDB connection successful!")
        return True
        
    except Exception as e:
        print(f"\nMongoDB connection failed: {e}")
        return False

if __name__ == "__main__":
    test_mongo_connection()
