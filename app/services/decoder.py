import math
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Tuple, Optional

def get_category_name(col_name: str, group_name: str, separator: str) -> str:
    """
    Extracts the category name from a column name by removing the group prefix and separator.
    Falls back to the last segment after the separator.
    """
    prefix = f"{group_name}{separator}"
    if col_name.startswith(prefix):
        return col_name[len(prefix):]
    return col_name.split(separator)[-1]

def evaluate_row_group(
    row_values: Dict[str, Any],
    group_name: str,
    separator: str,
    probability_mode: bool = False,
    threshold: float = 0.7
) -> Dict[str, Any]:
    """
    Evaluates a single row for a specific one-hot group.
    
    Returns a dictionary of:
    {
        "status": "VALID" | "AMBIGUOUS" | "UNKNOWN" | "INVALID",
        "decoded_value": str | None,
        "confidence": float,
        "reason": str,
        "candidates": List[str],
        "original_values": Dict[str, Any]
    }
    """
    # Map original column names to their category names
    cat_to_col = {get_category_name(col, group_name, separator): col for col in row_values.keys()}
    categories = list(cat_to_col.keys())
    
    # 1. Check for missing/null values
    has_nan = False
    coerced_values = {}
    for cat, col in cat_to_col.items():
        val = row_values[col]
        # Check for pandas/numpy NaN or None
        if pd.isna(val) or val is None:
            has_nan = True
            coerced_values[cat] = None
        else:
            try:
                coerced_values[cat] = float(val)
            except (ValueError, TypeError):
                has_nan = True
                coerced_values[cat] = None

    if has_nan:
        return {
            "status": "INVALID",
            "decoded_value": None,
            "confidence": 0.0,
            "reason": "Missing or non-numeric value (NaN/null) detected in one-hot columns.",
            "candidates": [],
            "original_values": row_values
        }

    # 2. Probability Mode
    if probability_mode:
        # Verify values are valid probabilities [0, 1]
        invalid_probs = [cat for cat, val in coerced_values.items() if val < -1e-5 or val > 1.0 + 1e-5]
        if invalid_probs:
            return {
                "status": "INVALID",
                "decoded_value": None,
                "confidence": 0.0,
                "reason": f"Value out of probability range [0, 1] in category columns: {invalid_probs}.",
                "candidates": [],
                "original_values": row_values
            }
            
        # Find maximum probability
        max_val = max(coerced_values.values())
        # Find categories that match the max probability (handling small floating point errors)
        max_cats = [cat for cat, val in coerced_values.items() if abs(val - max_val) < 1e-5]
        
        # If there is a tie for the maximum value
        if len(max_cats) > 1:
            return {
                "status": "AMBIGUOUS",
                "decoded_value": None,
                "confidence": float(max_val),
                "reason": f"Tie for highest probability ({max_val:.2f}) between categories: {', '.join(max_cats)}.",
                "candidates": max_cats,
                "original_values": row_values
            }
            
        top_cat = max_cats[0]
        
        # Check if the highest probability meets the confidence threshold
        if max_val >= threshold:
            return {
                "status": "VALID",
                "decoded_value": top_cat,
                "confidence": float(max_val),
                "reason": f"Highest probability ({max_val:.2f}) meets the threshold of {threshold:.2f}.",
                "candidates": [top_cat],
                "original_values": row_values
            }
        else:
            # Ambiguous because it does not exceed threshold
            return {
                "status": "AMBIGUOUS",
                "decoded_value": None,
                "confidence": float(max_val),
                "reason": f"Highest probability ({max_val:.2f}) does not meet confidence threshold of {threshold:.2f}.",
                "candidates": [top_cat],
                "original_values": row_values
            }
            
    # 3. Standard Binary Mode
    else:
        # Check for non-binary values (must be exactly 0 or 1, allowing for float precision)
        non_binary_cats = []
        active_cats = []
        
        for cat, val in coerced_values.items():
            is_zero = abs(val) < 1e-5
            is_one = abs(val - 1.0) < 1e-5
            
            if is_one:
                active_cats.append(cat)
            elif not is_zero:
                non_binary_cats.append(cat)
                
        if non_binary_cats:
            return {
                "status": "INVALID",
                "decoded_value": None,
                "confidence": 0.0,
                "reason": f"Non-binary values detected in categories: {', '.join(non_binary_cats)}.",
                "candidates": [],
                "original_values": row_values
            }
            
        if len(active_cats) == 1:
            return {
                "status": "VALID",
                "decoded_value": active_cats[0],
                "confidence": 1.0,
                "reason": f"Exactly one active category '{active_cats[0]}' detected.",
                "candidates": active_cats,
                "original_values": row_values
            }
        elif len(active_cats) > 1:
            return {
                "status": "AMBIGUOUS",
                "decoded_value": None,
                "confidence": 0.0,
                "reason": f"Multiple active categories detected: {', '.join(active_cats)}.",
                "candidates": active_cats,
                "original_values": row_values
            }
        else: # len(active_cats) == 0
            return {
                "status": "UNKNOWN",
                "decoded_value": None,
                "confidence": 0.0,
                "reason": "No active category detected (all columns are 0).",
                "candidates": [],
                "original_values": row_values
            }

def apply_ambiguity_policy(
    evaluation: Dict[str, Any],
    policy: str
) -> Dict[str, Any]:
    """
    Applies the chosen ambiguity policy to the raw evaluation results.
    Modifies the 'decoded_value' of non-VALID rows according to policy.
    
    Policies:
    - 'strict': Sets decoded_value to None for all non-VALID statuses.
    - 'mark_ambiguous': Sets decoded_value to '[AMBIGUOUS]', '[UNKNOWN]', or '[INVALID]'.
    - 'return_candidates': Sets decoded_value to joined candidates list.
    - 'select_first': Sets decoded_value to the first available candidate for AMBIGUOUS.
    """
    status = evaluation["status"]
    if status == "VALID":
        return evaluation
        
    result = evaluation.copy()
    candidates = evaluation["candidates"]
    
    if policy == "strict":
        result["decoded_value"] = None
    elif policy == "mark_ambiguous":
        if status == "AMBIGUOUS":
            result["decoded_value"] = "[AMBIGUOUS]"
        elif status == "UNKNOWN":
            result["decoded_value"] = "[UNKNOWN]"
        else:
            result["decoded_value"] = "[INVALID]"
    elif policy == "return_candidates":
        if status == "AMBIGUOUS" and candidates:
            result["decoded_value"] = ", ".join(candidates)
        elif status == "UNKNOWN":
            result["decoded_value"] = "[UNKNOWN]"
        else:
            result["decoded_value"] = "[INVALID]"
    elif policy == "select_first":
        if status == "AMBIGUOUS" and candidates:
            result["decoded_value"] = candidates[0]
        elif status == "UNKNOWN":
            result["decoded_value"] = "[UNKNOWN]"
        else:
            result["decoded_value"] = "[INVALID]"
            
    return result

def decode_dataset(
    df: pd.DataFrame,
    groups: List[Dict[str, Any]],
    policy: str = "mark_ambiguous",
    probability_mode: bool = False,
    threshold: float = 0.7
) -> Tuple[pd.DataFrame, List[Dict[str, Any]], Dict[str, int]]:
    """
    Runs inverse decoding on the entire DataFrame for the specified groups.
    
    Returns:
        1. A new DataFrame containing the original columns plus the decoded and status columns for each group.
        2. A list of row-by-row result dictionaries to be saved in MongoDB.
        3. A dictionary of overall counts (valid, ambiguous, unknown, invalid).
    """
    decoded_df = df.copy()
    db_results = []
    
    counts = {
        "valid": 0,
        "ambiguous": 0,
        "unknown": 0,
        "invalid": 0
    }
    
    # Pre-calculate category column mappings for efficiency
    for group in groups:
        group_name = group["name"]
        group_cols = group["columns"]
        separator = group.get("separator", "_")
        
        # Verify columns exist in the DataFrame
        existing_cols = [c for c in group_cols if c in df.columns]
        if not existing_cols:
            continue
            
        decoded_values = []
        status_values = []
        
        for idx, row in df.iterrows():
            # Get values for this row
            row_vals = {col: row[col] for col in existing_cols}
            
            # Evaluate
            raw_eval = evaluate_row_group(
                row_values=row_vals,
                group_name=group_name,
                separator=separator,
                probability_mode=probability_mode,
                threshold=threshold
            )
            
            # Apply policy
            final_eval = apply_ambiguity_policy(raw_eval, policy)
            
            # Append decoded output
            decoded_values.append(final_eval["decoded_value"])
            status_values.append(final_eval["status"])
            
            # Update counts
            status_lower = final_eval["status"].lower()
            counts[status_lower] += 1
            
            # Prepare MongoDB record (without job_id and dataset_id, added in route level)
            db_results.append({
                "row_index": int(idx),
                "group_name": group_name,
                "decoded_value": final_eval["decoded_value"],
                "status": final_eval["status"],
                "confidence": final_eval["confidence"],
                "reason": final_eval["reason"],
                "candidates": final_eval["candidates"],
                "original_values": {str(k): (v if not pd.isna(v) else None) for k, v in row_vals.items()}
            })
            
        # Add new columns to the output DataFrame
        decoded_df[f"{group_name}_Decoded"] = decoded_values
        decoded_df[f"{group_name}_Status"] = status_values
        
    return decoded_df, db_results, counts
