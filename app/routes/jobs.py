import os
from fastapi import APIRouter, Depends, HTTPException, status, Query
from fastapi.responses import FileResponse
from bson import ObjectId
from datetime import datetime, timezone
import pandas as pd
from pathlib import Path
from typing import Optional, List

from backend.app.schemas.jobs import DecodeRequest, JobOut, StatsOut
from backend.app.database import datasets_col, decoding_jobs_col, decoding_results_col
from backend.app.utils.security import get_current_user
from backend.app.services.decoder import decode_dataset
from backend.app.services.stats import calculate_job_stats
from backend.app.config import settings

router = APIRouter(prefix="/jobs", tags=["Decoding Jobs"])

# Path to the uploads directory in the workspace root
BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
UPLOAD_PATH = BASE_DIR / settings.UPLOAD_DIR

@router.post("/datasets/{id}/decode", status_code=status.HTTP_201_CREATED)
def trigger_dataset_decoding(
    id: str,
    req: DecodeRequest,
    current_user: dict = Depends(get_current_user)
):
    """
    Decodes an uploaded dataset using the provided column groupings, policies, and parameters.
    Saves metadata in MongoDB and writes decoded outputs (CSV/XLSX) to disk for download.
    """
    # 1. Fetch dataset metadata
    try:
        dataset = datasets_col.find_one({"_id": ObjectId(id), "user_id": str(current_user["_id"])})
    except Exception:
         raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid dataset ID format.")
         
    if not dataset:
         raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset not found or unauthorized.")
         
    filepath = Path(dataset["file_path"])
    if not filepath.exists():
         raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset file not found on disk.")
         
    # 2. Read dataset into Pandas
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
         
    # 3. Perform decoding
    try:
        groups_dict = [g.model_dump() for g in req.groups]
        decoded_df, db_results, counts = decode_dataset(
            df=df,
            groups=groups_dict,
            policy=req.policy,
            probability_mode=req.probability_mode,
            threshold=req.threshold
        )
    except Exception as e:
         raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Decoding engine error: {str(e)}")
         
    # 4. Insert Job Summary record in MongoDB
    job_id = ObjectId()
    job_doc = {
        "_id": job_id,
        "dataset_id": id,
        "user_id": str(current_user["_id"]),
        "groups": groups_dict,
        "policy": req.policy,
        "probability_mode": req.probability_mode,
        "threshold": req.threshold,
        "valid_count": counts["valid"],
        "ambiguous_count": counts["ambiguous"],
        "unknown_count": counts["unknown"],
        "invalid_count": counts["invalid"],
        "created_at": datetime.now(timezone.utc)
    }
    decoding_jobs_col.insert_one(job_doc)
    
    # 5. Populate IDs and save logs to decoding_results collection
    for res in db_results:
        res["job_id"] = job_id
        res["dataset_id"] = ObjectId(id)
        
    if db_results:
        decoding_results_col.insert_many(db_results)
        
    # 6. Save final decoded outputs (CSV, XLSX) and errors report locally
    csv_path = UPLOAD_PATH / f"{job_id}_decoded.csv"
    xlsx_path = UPLOAD_PATH / f"{job_id}_decoded.xlsx"
    error_csv_path = UPLOAD_PATH / f"{job_id}_errors.csv"
    
    try:
        # Write CSV
        decoded_df.to_csv(csv_path, index=False)
        # Write Excel
        decoded_df.to_excel(xlsx_path, index=False)
        
        # Filter for rows that contains errors in any of the groups
        status_cols = [f"{g['name']}_Status" for g in groups_dict]
        error_df = decoded_df.copy()
        if status_cols:
            has_error = error_df[status_cols].ne("VALID").any(axis=1)
            error_df = error_df[has_error]
            
        error_df.to_csv(error_csv_path, index=False)
    except Exception as e:
        print(f"Warning: Failed to save decoding job results files to storage: {e}")
        
    # Update dataset status in DB
    datasets_col.update_one({"_id": ObjectId(id)}, {"$set": {"status": "completed"}})
    
    return {
        "job_id": str(job_id),
        "valid_count": counts["valid"],
        "ambiguous_count": counts["ambiguous"],
        "unknown_count": counts["unknown"],
        "invalid_count": counts["invalid"]
    }

@router.get("/{id}")
def get_job_summary(id: str, current_user: dict = Depends(get_current_user)):
    """
    Returns the basic metadata summary of a decoding job.
    """
    try:
        job = decoding_jobs_col.find_one({"_id": ObjectId(id), "user_id": str(current_user["_id"])})
    except Exception:
         raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid job ID format.")
         
    if not job:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")
        
    return {
        "id": str(job["_id"]),
        "dataset_id": str(job["dataset_id"]),
        "user_id": str(job["user_id"]),
        "groups": job["groups"],
        "policy": job["policy"],
        "probability_mode": job.get("probability_mode", False),
        "threshold": job.get("threshold", 0.7),
        "valid_count": job["valid_count"],
        "ambiguous_count": job["ambiguous_count"],
        "unknown_count": job["unknown_count"],
        "invalid_count": job["invalid_count"],
        "created_at": job["created_at"]
    }

@router.get("/{id}/results")
def get_job_row_results(
    id: str,
    page: int = Query(1, ge=1),
    limit: int = Query(50, ge=1, le=100),
    status: Optional[str] = Query("all"),
    search: Optional[str] = Query(None),
    current_user: dict = Depends(get_current_user)
):
    """
    Retrieves paginated, filtered, and searchable row-by-row decoding evaluation details.
    """
    # Verify job owner
    try:
        job = decoding_jobs_col.find_one({"_id": ObjectId(id), "user_id": str(current_user["_id"])})
    except Exception:
         raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid job ID format.")
         
    if not job:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")
        
    # Build filter query
    query = {"job_id": ObjectId(id)}
    
    if status and status.upper() != "ALL":
        query["status"] = status.upper()
        
    if search and search.strip():
        search_str = search.strip()
        search_conditions = []
        
        # Check if searching for a specific row index (integer)
        try:
            row_idx = int(search_str)
            search_conditions.append({"row_index": row_idx})
        except ValueError:
            pass
            
        # Text fields search (regex case-insensitive)
        search_conditions.append({"decoded_value": {"$regex": search_str, "$options": "i"}})
        search_conditions.append({"reason": {"$regex": search_str, "$options": "i"}})
        search_conditions.append({"group_name": {"$regex": search_str, "$options": "i"}})
        query["$or"] = search_conditions

    # Query items with pagination
    total_items = decoding_results_col.count_documents(query)
    cursor = decoding_results_col.find(query).sort("row_index", 1).skip((page - 1) * limit).limit(limit)
    
    results = []
    for r in cursor:
        results.append({
            "id": str(r["_id"]),
            "job_id": str(r["job_id"]),
            "dataset_id": str(r["dataset_id"]),
            "row_index": r["row_index"],
            "group_name": r["group_name"],
            "decoded_value": r["decoded_value"],
            "status": r["status"],
            "confidence": r["confidence"],
            "reason": r["reason"],
            "candidates": r["candidates"],
            "original_values": r["original_values"]
        })
        
    return {
        "total": total_items,
        "page": page,
        "limit": limit,
        "results": results
    }

@router.get("/{id}/statistics")
def get_job_statistics(id: str, current_user: dict = Depends(get_current_user)):
    """
    Returns rich, detailed summary and group-by-group percentage statistics for a job.
    """
    # Verify job owner
    try:
        job = decoding_jobs_col.find_one({"_id": ObjectId(id), "user_id": str(current_user["_id"])})
    except Exception:
         raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid job ID format.")
         
    if not job:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")
        
    stats = calculate_job_stats(id)
    return stats

@router.get("/{id}/download/csv")
def download_decoded_csv(id: str, current_user: dict = Depends(get_current_user)):
    """
    Downloads the full decoded CSV dataset.
    """
    try:
        job = decoding_jobs_col.find_one({"_id": ObjectId(id), "user_id": str(current_user["_id"])})
    except Exception:
         raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid job ID format.")
         
    if not job:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")
        
    csv_path = UPLOAD_PATH / f"{id}_decoded.csv"
    if not csv_path.exists():
         raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Decoded CSV file not found on disk.")
         
    # Fetch dataset filename to create nice download name
    dataset = datasets_col.find_one({"_id": ObjectId(job["dataset_id"])})
    filename = dataset["filename"] if dataset else "dataset.csv"
    base_name = os.path.splitext(filename)[0]
    
    return FileResponse(
        path=csv_path,
        media_type="text/csv",
        filename=f"{base_name}_decoded.csv"
    )

@router.get("/{id}/download/xlsx")
def download_decoded_xlsx(id: str, current_user: dict = Depends(get_current_user)):
    """
    Downloads the full decoded Excel XLSX dataset.
    """
    try:
        job = decoding_jobs_col.find_one({"_id": ObjectId(id), "user_id": str(current_user["_id"])})
    except Exception:
         raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid job ID format.")
         
    if not job:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")
        
    xlsx_path = UPLOAD_PATH / f"{id}_decoded.xlsx"
    if not xlsx_path.exists():
         raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Decoded XLSX file not found on disk.")
         
    dataset = datasets_col.find_one({"_id": ObjectId(job["dataset_id"])})
    filename = dataset["filename"] if dataset else "dataset.xlsx"
    base_name = os.path.splitext(filename)[0]
    
    return FileResponse(
        path=xlsx_path,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        filename=f"{base_name}_decoded.xlsx"
    )

@router.get("/{id}/download/errors")
def download_errors_csv(id: str, current_user: dict = Depends(get_current_user)):
    """
    Downloads the CSV report containing only ambiguous, unknown, and invalid rows.
    """
    try:
        job = decoding_jobs_col.find_one({"_id": ObjectId(id), "user_id": str(current_user["_id"])})
    except Exception:
         raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid job ID format.")
         
    if not job:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")
        
    error_path = UPLOAD_PATH / f"{id}_errors.csv"
    if not error_path.exists():
         raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Errors CSV report not found on disk.")
         
    dataset = datasets_col.find_one({"_id": ObjectId(job["dataset_id"])})
    filename = dataset["filename"] if dataset else "dataset.csv"
    base_name = os.path.splitext(filename)[0]
    
    return FileResponse(
        path=error_path,
        media_type="text/csv",
        filename=f"{base_name}_decoding_errors.csv"
    )
