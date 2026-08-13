from fastapi import APIRouter, Depends, HTTPException, status
from backend.app.schemas.auth import UserRegister, UserLogin, UserOut, Token
from backend.app.database import users_col
from backend.app.utils.security import hash_password, verify_password, create_access_token, get_current_user
from datetime import datetime, timezone
from bson import ObjectId

router = APIRouter(prefix="/auth", tags=["Authentication"])

@router.post("/register", response_model=UserOut, status_code=status.HTTP_201_CREATED)
def register(user_in: UserRegister):
    """
    Registers a new user in the database. Hashes the password and checks for duplicates.
    """
    # Check if email is already taken
    existing_user = users_col.find_one({"email": user_in.email})
    if existing_user:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="A user with this email already exists."
        )
        
    # Build user record
    new_user = {
        "name": user_in.name,
        "email": user_in.email,
        "password_hash": hash_password(user_in.password),
        "created_at": datetime.now(timezone.utc)
    }
    
    # Save to db
    result = users_col.insert_one(new_user)
    
    return {
        "id": str(result.inserted_id),
        "name": new_user["name"],
        "email": new_user["email"],
        "created_at": new_user["created_at"]
    }

@router.post("/login", response_model=Token)
def login(credentials: UserLogin):
    """
    Authenticates a user and returns a JWT access token.
    """
    user = users_col.find_one({"email": credentials.email})
    if not user or not verify_password(credentials.password, user["password_hash"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password."
        )
        
    # Subject of JWT is the user's MongoDB ObjectId string
    access_token = create_access_token(data={"sub": str(user["_id"])})
    return {
        "access_token": access_token,
        "token_type": "bearer"
    }

@router.get("/me", response_model=UserOut)
def get_me(current_user: dict = Depends(get_current_user)):
    """
    Retrieves the current authenticated user's profile information.
    """
    return {
        "id": str(current_user["_id"]),
        "name": current_user["name"],
        "email": current_user["email"],
        "created_at": current_user["created_at"]
    }
