from typing import Dict, List, Any
from bson import ObjectId
from backend.app.database import datasets_col, decoding_jobs_col, decoding_results_col

def calculate_dashboard_stats(user_id: str) -> Dict[str, Any]:
    """
    Calculates summary statistics for a user's dashboard.
    """
    uid = str(user_id)
    
    # 1. Total datasets
    total_datasets = datasets_col.count_documents({"user_id": uid})
    
    # 2. Total rows uploaded
    datasets = list(datasets_col.find({"user_id": uid}, {"rows": 1}))
    total_rows_processed = sum(d.get("rows", 0) for d in datasets)
    
    # 3. Sum of decodings across all user jobs
    jobs = list(decoding_jobs_col.find({"user_id": uid}))
    
    valid_count = sum(j.get("valid_count", 0) for j in jobs)
    ambiguous_count = sum(j.get("ambiguous_count", 0) for j in jobs)
    unknown_count = sum(j.get("unknown_count", 0) for j in jobs)
    invalid_count = sum(j.get("invalid_count", 0) for j in jobs)
    total_decoded = valid_count + ambiguous_count + unknown_count + invalid_count
    
    # 4. Dataset processing history for charts
    history = []
    # Sort datasets by upload date
    sorted_datasets = list(datasets_col.find({"user_id": uid}).sort("uploaded_at", 1))
    for d in sorted_datasets:
        dataset_id = str(d["_id"])
        # Find the latest decoding job for this dataset
        latest_job = decoding_jobs_col.find_one(
            {"dataset_id": dataset_id},
            sort=[("created_at", -1)]
        )
        
        job_stats = None
        if latest_job:
            job_stats = {
                "job_id": str(latest_job["_id"]),
                "valid": latest_job.get("valid_count", 0),
                "ambiguous": latest_job.get("ambiguous_count", 0),
                "unknown": latest_job.get("unknown_count", 0),
                "invalid": latest_job.get("invalid_count", 0),
                "policy": latest_job.get("policy", "mark_ambiguous"),
                "created_at": latest_job["created_at"].isoformat() if latest_job.get("created_at") else None
            }
            
        history.append({
            "dataset_id": dataset_id,
            "filename": d["filename"],
            "rows": d["rows"],
            "columns": d["columns"],
            "uploaded_at": d["uploaded_at"].isoformat() if d.get("uploaded_at") else None,
            "status": d.get("status", "uploaded"),
            "decoding": job_stats
        })
        
    return {
        "total_datasets": total_datasets,
        "total_rows_processed": total_rows_processed,
        "total_decoded": total_decoded,
        "valid_count": valid_count,
        "ambiguous_count": ambiguous_count,
        "unknown_count": unknown_count,
        "invalid_count": invalid_count,
        "history": history
    }

def calculate_job_stats(job_id: str) -> Dict[str, Any]:
    """
    Calculates detailed statistics for a specific decoding job, including group-level details.
    """
    job = decoding_jobs_col.find_one({"_id": ObjectId(job_id)})
    if not job:
        return {}
        
    valid = job.get("valid_count", 0)
    ambiguous = job.get("ambiguous_count", 0)
    unknown = job.get("unknown_count", 0)
    invalid = job.get("invalid_count", 0)
    total = valid + ambiguous + unknown + invalid
    
    # Percentages
    valid_pct = (valid / total * 100) if total > 0 else 0
    ambiguous_pct = (ambiguous / total * 100) if total > 0 else 0
    unknown_pct = (unknown / total * 100) if total > 0 else 0
    invalid_pct = (invalid / total * 100) if total > 0 else 0
    
    # Calculate group-level breakdown from results
    pipeline = [
        {"$match": {"job_id": ObjectId(job_id)}},
        {"$group": {
            "_id": {"group_name": "$group_name", "status": "$status"},
            "count": {"$sum": 1}
        }}
    ]
    
    group_data = list(decoding_results_col.aggregate(pipeline))
    
    # Format group statistics
    # group_stats: { group_name: { VALID: count, AMBIGUOUS: count, ... } }
    group_stats = {}
    for item in group_data:
        g_name = item["_id"]["group_name"]
        status = item["_id"]["status"]
        count = item["count"]
        
        if g_name not in group_stats:
            group_stats[g_name] = {"VALID": 0, "AMBIGUOUS": 0, "UNKNOWN": 0, "INVALID": 0, "total": 0}
            
        group_stats[g_name][status] = count
        group_stats[g_name]["total"] += count
        
    group_breakdown = []
    for g_name, stats in group_stats.items():
        g_total = stats["total"]
        group_breakdown.append({
            "group_name": g_name,
            "valid_count": stats["VALID"],
            "ambiguous_count": stats["AMBIGUOUS"],
            "unknown_count": stats["UNKNOWN"],
            "invalid_count": stats["INVALID"],
            "total_count": g_total,
            "valid_percent": (stats["VALID"] / g_total * 100) if g_total > 0 else 0,
            "ambiguous_percent": (stats["AMBIGUOUS"] / g_total * 100) if g_total > 0 else 0,
            "unknown_percent": (stats["UNKNOWN"] / g_total * 100) if g_total > 0 else 0,
            "invalid_percent": (stats["INVALID"] / g_total * 100) if g_total > 0 else 0,
        })
        
    return {
        "job_id": str(job["_id"]),
        "dataset_id": str(job["dataset_id"]),
        "policy": job.get("policy", "mark_ambiguous"),
        "probability_mode": job.get("probability_mode", False),
        "threshold": job.get("threshold", 0.7),
        "created_at": job["created_at"].isoformat() if job.get("created_at") else None,
        "summary": {
            "valid_count": valid,
            "ambiguous_count": ambiguous,
            "unknown_count": unknown,
            "invalid_count": invalid,
            "total_count": total,
            "valid_percent": round(valid_pct, 2),
            "ambiguous_percent": round(ambiguous_pct, 2),
            "unknown_percent": round(unknown_pct, 2),
            "invalid_percent": round(invalid_pct, 2)
        },
        "group_breakdown": group_breakdown
    }
