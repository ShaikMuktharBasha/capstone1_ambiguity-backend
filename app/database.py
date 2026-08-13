from pymongo import MongoClient
from pymongo.uri_parser import parse_uri
from backend.app.config import settings

# Establish client connection
client = MongoClient(settings.MONGO_URI)

# Safely extract database name from URI, falling back to 'ambiguity_safe_db'
db_name = "ambiguity_safe_db"
try:
    parsed = parse_uri(settings.MONGO_URI)
    if parsed.get("database"):
        db_name = parsed["database"]
except Exception:
    pass

db = client[db_name]

# Define collections
users_col = db["users"]
datasets_col = db["datasets"]
decoding_jobs_col = db["decoding_jobs"]
decoding_results_col = db["decoding_results"]

def init_db():
    """
    Initializes collections and creates indices for fast querying and data integrity.
    """
    try:
        # User email must be unique
        users_col.create_index("email", unique=True)
        
        # Datasets queries
        datasets_col.create_index("user_id")
        
        # Decoding jobs
        decoding_jobs_col.create_index("dataset_id")
        decoding_jobs_col.create_index("user_id")
        
        # Decoding results queries for dashboard metrics and pagination
        decoding_results_col.create_index("job_id")
        decoding_results_col.create_index("dataset_id")
        decoding_results_col.create_index("status")
        decoding_results_col.create_index([("job_id", 1), ("row_index", 1)])
        
        print("MongoDB Collections and Indexes initialized successfully.")
    except Exception as e:
        print(f"Error initializing database indexes: {e}")
