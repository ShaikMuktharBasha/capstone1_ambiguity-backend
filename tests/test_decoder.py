import os
import sys
from pathlib import Path
from unittest.mock import patch
import mongomock
import pandas as pd
import numpy as np
import pytest

# 1. Mock pymongo.MongoClient before importing backend code to use mongomock in memory
pymongo_patcher = patch('pymongo.MongoClient', new=mongomock.MongoClient)
pymongo_patcher.start()

# Add backend directory to path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from backend.app.services.decoder import evaluate_row_group, apply_ambiguity_policy, decode_dataset
from backend.app.services.detector import detect_one_hot_groups
from backend.app.database import users_col, datasets_col, decoding_jobs_col
from fastapi.testclient import TestClient
from backend.app.main import app

client = TestClient(app)

# Test cases for the inverse decoding engine
def test_decoding_cases():
    group_name = "color"
    separator = "_"
    
    # Case 1: [1, 0, 0] => VALID / Red
    row_1 = {"color_Red": 1, "color_Blue": 0, "color_Green": 0}
    eval_1 = evaluate_row_group(row_1, group_name, separator)
    assert eval_1["status"] == "VALID"
    assert eval_1["decoded_value"] == "Red"
    assert eval_1["confidence"] == 1.0

    # Case 2: [0, 1, 0] => VALID / Blue
    row_2 = {"color_Red": 0, "color_Blue": 1, "color_Green": 0}
    eval_2 = evaluate_row_group(row_2, group_name, separator)
    assert eval_2["status"] == "VALID"
    assert eval_2["decoded_value"] == "Blue"
    assert eval_2["confidence"] == 1.0

    # Case 3: [1, 1, 0] => AMBIGUOUS
    row_3 = {"color_Red": 1, "color_Blue": 1, "color_Green": 0}
    eval_3 = evaluate_row_group(row_3, group_name, separator)
    assert eval_3["status"] == "AMBIGUOUS"
    assert eval_3["decoded_value"] is None
    assert "Red" in eval_3["candidates"]
    assert "Blue" in eval_3["candidates"]

    # Case 4: [0, 0, 0] => UNKNOWN
    row_4 = {"color_Red": 0, "color_Blue": 0, "color_Green": 0}
    eval_4 = evaluate_row_group(row_4, group_name, separator)
    assert eval_4["status"] == "UNKNOWN"
    assert eval_4["decoded_value"] is None

    # Case 5: [1, 0, 0.5] => INVALID
    row_5 = {"color_Red": 1, "color_Blue": 0, "color_Green": 0.5}
    eval_5 = evaluate_row_group(row_5, group_name, separator)
    assert eval_5["status"] == "INVALID"
    assert eval_5["decoded_value"] is None
    assert "Non-binary values detected" in eval_5["reason"]

    # Case 6: [None, 0, 0] => INVALID (Missing values rule)
    row_6 = {"color_Red": None, "color_Blue": 0, "color_Green": 0}
    eval_6 = evaluate_row_group(row_6, group_name, separator)
    assert eval_6["status"] == "INVALID"
    assert eval_6["decoded_value"] is None
    assert "Missing or non-numeric value" in eval_6["reason"]


def test_decoding_policies():
    # Setup an ambiguous raw evaluation result
    raw_eval = {
        "status": "AMBIGUOUS",
        "decoded_value": None,
        "confidence": 0.0,
        "reason": "Multiple active categories",
        "candidates": ["Red", "Blue"],
        "original_values": {"color_Red": 1, "color_Blue": 1, "color_Green": 0}
    }

    # Strict: decoded value is None
    res_strict = apply_ambiguity_policy(raw_eval, "strict")
    assert res_strict["decoded_value"] is None

    # Mark Ambiguous: decoded value is [AMBIGUOUS]
    res_mark = apply_ambiguity_policy(raw_eval, "mark_ambiguous")
    assert res_mark["decoded_value"] == "[AMBIGUOUS]"

    # Return All Candidates: decoded value is Red, Blue
    res_candidates = apply_ambiguity_policy(raw_eval, "return_candidates")
    assert res_candidates["decoded_value"] == "Red, Blue"

    # Select First: decoded value is Red
    res_first = apply_ambiguity_policy(raw_eval, "select_first")
    assert res_first["decoded_value"] == "Red"


def test_probability_mode():
    group_name = "color"
    separator = "_"
    
    # max probability meets threshold (0.80 >= 0.70) => Red
    row_prob_1 = {"color_Red": 0.80, "color_Blue": 0.15, "color_Green": 0.05}
    eval_prob_1 = evaluate_row_group(row_prob_1, group_name, separator, probability_mode=True, threshold=0.70)
    assert eval_prob_1["status"] == "VALID"
    assert eval_prob_1["decoded_value"] == "Red"
    assert eval_prob_1["confidence"] == 0.80

    # max probability does not meet threshold (0.50 < 0.70) => AMBIGUOUS
    row_prob_2 = {"color_Red": 0.45, "color_Blue": 0.50, "color_Green": 0.05}
    eval_prob_2 = evaluate_row_group(row_prob_2, group_name, separator, probability_mode=True, threshold=0.70)
    assert eval_prob_2["status"] == "AMBIGUOUS"
    assert eval_prob_2["decoded_value"] is None
    assert eval_prob_2["candidates"] == ["Blue"]


def test_one_hot_column_detection():
    # Setup mock dataframe containing one-hot columns with different separators
    data = {
        "color_Red": [1, 0, 1, 0],
        "color_Blue": [0, 1, 0, 0],
        "color_Green": [0, 0, 0, 1],
        "city-Delhi": [1, 0, 0, 1],
        "city-Chennai": [0, 1, 1, 0],
        "age": [25, 30, 45, 21],  # numerical non-one-hot
        "name": ["A", "B", "C", "D"] # string column
    }
    df = pd.DataFrame(data)
    
    detected = detect_one_hot_groups(df)
    
    # Should detect "color" with separator "_" and "city" with separator "-"
    group_names = [g["name"] for g in detected]
    assert "color" in group_names
    assert "city" in group_names
    assert "age" not in group_names
    
    color_group = next(g for g in detected if g["name"] == "color")
    assert color_group["separator"] == "_"
    assert set(color_group["columns"]) == {"color_Red", "color_Blue", "color_Green"}
    
    city_group = next(g for g in detected if g["name"] == "city")
    assert city_group["separator"] == "-"
    assert set(city_group["columns"]) == {"city-Delhi", "city-Chennai"}


def test_auth_api_routes():
    # Clean the users collection
    users_col.delete_many({})
    
    # Test Register
    reg_payload = {
        "name": "Test User",
        "email": "test@example.com",
        "password": "securepassword123"
    }
    response = client.post("/api/auth/register", json=reg_payload)
    assert response.status_code == 201
    json_data = response.json()
    assert json_data["email"] == "test@example.com"
    assert json_data["name"] == "Test User"
    assert "id" in json_data
    
    # Test Register Duplicate
    response_dup = client.post("/api/auth/register", json=reg_payload)
    assert response_dup.status_code == 400
    
    # Test Login
    login_payload = {
        "email": "test@example.com",
        "password": "securepassword123"
    }
    response_login = client.post("/api/auth/login", json=login_payload)
    assert response_login.status_code == 200
    token_data = response_login.json()
    assert "access_token" in token_data
    assert token_data["token_type"] == "bearer"
    
    # Test Protected /me endpoint
    headers = {"Authorization": f"Bearer {token_data['access_token']}"}
    response_me = client.get("/api/auth/me", headers=headers)
    assert response_me.status_code == 200
    me_data = response_me.json()
    assert me_data["email"] == "test@example.com"
    assert me_data["name"] == "Test User"
