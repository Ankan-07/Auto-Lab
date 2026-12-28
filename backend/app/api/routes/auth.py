from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from app.core.database import get_db
from app.core.auth import get_current_user
from app.core.security import (
    hash_password, verify_password,
    create_access_token, create_refresh_token, decode_token
)
from app.models.user import User
from app.schemas.auth import ChangePasswordRequest, UserRegister, UserLogin, TokenResponse, UserResponse

router = APIRouter(prefix="/auth", tags=["Authentication"])


@router.post("/register", response_model=UserResponse, status_code=201)
def register(user_data: UserRegister, db: Session = Depends(get_db)):
    existing = db.query(User).filter(User.email == user_data.email).first()
    if existing:
        raise HTTPException(status_code=400, detail="Email already registered")

    user = User(
        email           = user_data.email,
        hashed_password = hash_password(user_data.password)
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


@router.post("/login", response_model=TokenResponse)
def login(user_data: UserLogin, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == user_data.email).first()

    if not user or not verify_password(user_data.password, user.hashed_password):
        raise HTTPException(status_code=401, detail="Invalid email or password")

    if not user.is_active:
        raise HTTPException(status_code=400, detail="Account is deactivated")

    return TokenResponse(
        access_token  = create_access_token(data={"sub": str(user.id)}),
        refresh_token = create_refresh_token(data={"sub": str(user.id)})
    )


@router.get("/me", response_model=UserResponse)
def get_me(current_user: User = Depends(get_current_user)):
    return current_user


@router.post("/change-password")
def change_password(
    request: ChangePasswordRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if len(request.new_password) < 6:
        raise HTTPException(status_code=400, detail="New password must be at least 6 characters")
    if len(request.new_password.encode("utf-8")) > 72:
        raise HTTPException(status_code=400, detail="New password must be at most 72 UTF-8 bytes")
    if "\x00" in request.new_password:
        raise HTTPException(status_code=400, detail="New password contains an invalid character")
    if "\x00" in request.current_password:
        raise HTTPException(status_code=400, detail="Current password is incorrect")
    if not verify_password(request.current_password, current_user.hashed_password):
        raise HTTPException(status_code=400, detail="Current password is incorrect")

    changed = db.query(User).filter(
        User.id == current_user.id,
        User.hashed_password == current_user.hashed_password,
        User.is_active.is_(True),
    ).update({"hashed_password": hash_password(request.new_password)})
    if not changed:
        db.rollback()
        raise HTTPException(status_code=409, detail="Account credentials changed. Please sign in again.")
    db.commit()
    return {"message": "Password updated"}


@router.post("/refresh")
def refresh_token(payload: dict, db: Session = Depends(get_db)):
    token = payload.get("refresh_token")
    if not token:
        raise HTTPException(status_code=401, detail="Refresh token required")

    data = decode_token(token)
    if not data or data.get("type") != "refresh":
        raise HTTPException(status_code=401, detail="Invalid refresh token")

    user = db.query(User).filter(User.id == int(data["sub"])).first()
    if not user:
        raise HTTPException(status_code=401, detail="User not found")

    return {
        "access_token": create_access_token(data={"sub": str(user.id)}),
        "token_type":   "bearer"
    }
