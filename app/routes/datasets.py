import os
from pathlib import Path
from datetime import datetime, timezone
from bson import ObjectId
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, status
import pandas as pd
import numpy as np

from backend.app.config import settings
from backend.app.database import datasets_col, decoding_jobs_col, decoding_results_col
from backend.app.utils.security import get_current_user
from backend.app.services.detector import detect_one_hot_groups

router = APIRouter(prefix="/datasets", tags=["Datasets"])

# Workspace root directory path resolution
BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
UPLOAD_PATH = BASE_DIR / settings.UPLOAD_DIR

@router.post("/upload", status_code=status.HTTP_201_CREATED)
async def upload_dataset(
    file: UploadFile = File(...),
    current_user: dict = Depends(get_current_user)
):
    """
    Uploads a dataset file (.csv or .xlsx), performs structure and size validation,
    saves the file locally in the uploads folder, and returns metadata and auto-detected groups.
    """
    filename = file.filename
    ext = os.path.splitext(filename)[1].lower()
    
    # 1. Validate file extension
    if ext not in ['.csv', '.xlsx']:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported file format. Only CSV and XLSX (.xlsx) files are supported."
        )
        
    # 2. Read content in memory to check file size
    content = await file.read()
    file_size_mb = len(content) / (1024 * 1024)
    if file_size_mb > settings.MAX_FILE_SIZE_MB:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"File size exceeds the limit of {settings.MAX_FILE_SIZE_MB}MB."
        )
        
    # 3. Create dataset ID and save locally
    dataset_id = ObjectId()
    saved_filename = f"{dataset_id}{ext}"
    filepath = UPLOAD_PATH / saved_filename
    
    try:
        # Create directory if it doesn't exist
        os.makedirs(UPLOAD_PATH, exist_ok=True)
        with open(filepath, "wb") as f:
            f.write(content)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to save uploaded file locally: {str(e)}"
        )
        
    # 4. Parse using Pandas
    try:
        if ext == '.csv':
            try:
                df = pd.read_csv(filepath)
            except UnicodeDecodeError:
                # Fallback encoding if utf-8 fails
                df = pd.read_csv(filepath, encoding='latin1')
        else:
            df = pd.read_excel(filepath)
    except Exception as e:
        if filepath.exists():
            os.remove(filepath)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unable to parse dataset file. Ensure it is a valid CSV/Excel sheet. Error: {str(e)}"
        )
        
    if df.empty:
        if filepath.exists():
            os.remove(filepath)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty or contains no valid rows."
        )
        
    rows, cols = df.shape
    columns = list(df.columns)
    
    # 5. Insert dataset metadata document in MongoDB
    dataset_doc = {
        "_id": dataset_id,
        "user_id": str(current_user["_id"]),
        "filename": filename,
        "file_path": str(filepath),
        "rows": rows,
        "columns": cols,
        "column_names": columns,
        "uploaded_at": datetime.now(timezone.utc),
        "status": "uploaded"
    }
    datasets_col.insert_one(dataset_doc)
    
    # 6. Generate missing value metrics
    missing_values = df.isna().sum().to_dict()
    missing_values = {str(k): int(v) for k, v in missing_values.items()}
    
    # 7. Generate a safe head preview (replace NaN with None for JSON serialization)
    preview_df = df.head(10).replace({np.nan: None})
    preview = preview_df.to_dict(orient='records')
    
    # 8. Run automatic one-hot encoded groups detection
    detected_groups = detect_one_hot_groups(df)
    
    return {
        "id": str(dataset_id),
        "filename": filename,
        "rows": rows,
        "columns": cols,
        "column_names": columns,
        "missing_values": missing_values,
        "preview": preview,
        "detected_groups": detected_groups,
        "uploaded_at": dataset_doc["uploaded_at"]
    }

@router.get("")
def get_datasets(current_user: dict = Depends(get_current_user)):
    """
    Returns a list of all datasets uploaded by the current user.
    """
    datasets = list(datasets_col.find({"user_id": str(current_user["_id"])}).sort("uploaded_at", -1))
    result = []
    for d in datasets:
        result.append({
            "id": str(d["_id"]),
            "filename": d["filename"],
            "rows": d["rows"],
            "columns": d["columns"],
            "uploaded_at": d["uploaded_at"],
            "status": d.get("status", "uploaded")
        })
    return result

@router.get("/{id}")
def get_dataset_details(id: str, current_user: dict = Depends(get_current_user)):
    """
    Retrieves detailed metadata, missing value statistics, and a data preview for a dataset.
    """
    try:
        doc = datasets_col.find_one({"_id": ObjectId(id), "user_id": str(current_user["_id"])})
    except Exception:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid dataset ID format.")
        
    if not doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset not found.")
        
    filepath = Path(doc["file_path"])
    if not filepath.exists():
         raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset file not found on disk.")
         
    try:
        if filepath.suffix == '.csv':
            try:
                df = pd.read_csv(filepath)
            except UnicodeDecodeError:
                df = pd.read_csv(filepath, encoding='latin1')
        else:
            df = pd.read_excel(filepath)
    except Exception as e:
         raise HTTPException(
             status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
             detail=f"Failed to read dataset file: {str(e)}"
         )
         
    missing_values = df.isna().sum().to_dict()
    missing_values = {str(k): int(v) for k, v in missing_values.items()}
    
    preview_df = df.head(10).replace({np.nan: None})
    preview = preview_df.to_dict(orient='records')
    
    return {
        "id": str(doc["_id"]),
        "filename": doc["filename"],
        "rows": doc["rows"],
        "columns": doc["columns"],
        "column_names": doc["column_names"],
        "missing_values": missing_values,
        "preview": preview,
        "uploaded_at": doc["uploaded_at"],
        "status": doc.get("status", "uploaded")
    }

@router.delete("/{id}")
def delete_dataset(id: str, current_user: dict = Depends(get_current_user)):
    """
    Deletes a dataset document, its files from storage, and all associated jobs and results.
    """
    try:
        doc = datasets_col.find_one({"_id": ObjectId(id), "user_id": str(current_user["_id"])})
    except Exception:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid dataset ID format.")
        
    if not doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset not found.")
        
    # Delete from MongoDB collections
    datasets_col.delete_one({"_id": ObjectId(id)})
    decoding_jobs_col.delete_many({"dataset_id": id})
    decoding_results_col.delete_many({"dataset_id": ObjectId(id)})
    
    # Delete file from local uploads folder
    filepath = Path(doc["file_path"])
    if filepath.exists():
        try:
            os.remove(filepath)
        except Exception:
            pass
            
    return {"message": "Dataset and all associated jobs/results deleted successfully."}

@router.post("/{id}/detect-groups")
def force_detect_groups(id: str, current_user: dict = Depends(get_current_user)):
    """
    Force scans the dataset to detect one-hot groups.
    """
    try:
        doc = datasets_col.find_one({"_id": ObjectId(id), "user_id": str(current_user["_id"])})
    except Exception:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid dataset ID format.")
        
    if not doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset not found.")
        
    filepath = Path(doc["file_path"])
    if not filepath.exists():
         raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset file not found on disk.")
         
    try:
        if filepath.suffix == '.csv':
            try:
                df = pd.read_csv(filepath)
            except UnicodeDecodeError:
                df = pd.read_csv(filepath, encoding='latin1')
        else:
            df = pd.read_excel(filepath)
    except Exception as e:
         raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Failed to read dataset: {str(e)}")
         
    groups = detect_one_hot_groups(df)
    return {"groups": groups}
