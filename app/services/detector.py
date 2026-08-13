import pandas as pd
import numpy as np
from typing import List, Dict, Any

def detect_one_hot_groups(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """
    Scans a pandas DataFrame's columns and identifies potential one-hot encoded groups.
    Groups columns sharing a prefix and a common separator if they contain binary/probabilistic values.
    
    Args:
        df: The pandas DataFrame to inspect.
        
    Returns:
        A list of dictionaries representing detected groups:
        [
            {
                "name": "color",
                "columns": ["color_Red", "color_Blue", "color_Green"],
                "separator": "_"
            }
        ]
    """
    columns = list(df.columns)
    separators = ['__', '_', '-', '.', ' ']
    detected_groups = []
    
    # Columns already grouped will not be processed again
    assigned_columns = set()
    
    for sep in separators:
        # Group columns by split prefix
        potential_groups = {}
        for col in columns:
            if col in assigned_columns:
                continue
            if sep in col:
                parts = col.split(sep)
                # Split at the last separator occurrence to separate prefix and category suffix
                prefix = sep.join(parts[:-1])
                suffix = parts[-1]
                if prefix and suffix:
                    if prefix not in potential_groups:
                        potential_groups[prefix] = []
                    potential_groups[prefix].append(col)
        
        # Verify if candidates are indeed one-hot encoded
        for prefix, cols in potential_groups.items():
            if len(cols) < 2:
                continue
            
            # Verify if values in the columns look like one-hot encoded (binary or probabilities)
            is_one_hot = True
            for col in cols:
                try:
                    # Force conversion to numeric
                    col_series = pd.to_numeric(df[col], errors='coerce')
                    
                    # If column contains only NaNs after coercion (i.e. strings), it's not one-hot
                    if col_series.isna().all() and not df[col].isna().all():
                        is_one_hot = False
                        break
                    
                    # Check for values that violate [0, 1] range (with slight float buffer)
                    valid_vals = col_series.dropna()
                    if not valid_vals.empty:
                        out_of_bounds = valid_vals[(valid_vals < -1e-5) | (valid_vals > 1.0 + 1e-5)]
                        if not out_of_bounds.empty:
                            is_one_hot = False
                            break
                except Exception:
                    is_one_hot = False
                    break
            
            if is_one_hot:
                detected_groups.append({
                    "name": prefix,
                    "columns": cols,
                    "separator": sep
                })
                # Prevent columns from being grouped multiple times
                for col in cols:
                    assigned_columns.add(col)
                    
    return detected_groups
