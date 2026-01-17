"""Authentication routes - signup, login, logout, sessions."""

from datetime import datetime, timedelta
from typing import Optional

import jwt
from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..core.config import settings
from ..core.database import get_db
from ..core.security import (
    create_access_token,
    create_refresh_token,
    detect_device,
    generate_session_token,
    get_current_user,
    hash_password,
    verify_password,
)
from ..models import (
    Corporate,
    Lawyer,
    OtherUser,
    StudentRegistration,
    User,
    UserSession,
)
from pydantic import BaseModel, Field

from ..schemas.auth import (
    CorporateResponse,
    LawyerResponse,
    LoginRequest,
    LoginResponse,
    OtherUserResponse,
    PhoneVerificationRequest,
    RefreshTokenRequest,
    RefreshTokenResponse,
    SignupCorporate,
    SignupLawyer,
    SignupOther,
    SignupResponse,
    SignupStudent,
    StudentResponse,
    UserResponse,
    UserTypeCode,
    VerifyCodeRequest,
)


class AvatarUpdateRequest(BaseModel):
    """Request body for updating the current user's avatar"""
    avatar_id: int = Field(..., ge=1000, le=1014, description="Avatar ID between 1000 and 1014")

router = APIRouter(prefix="/auth", tags=["Authentication"])


async def get_user_by_email(db: AsyncSession, email: str) -> Optional[User]:
    """Retrieve a user by email address."""
    result = await db.execute(select(User).where(User.email == email))
    return result.scalar_one_or_none()


@router.post("/signup", response_model=SignupResponse, status_code=status.HTTP_201_CREATED)
async def signup(signup_data: dict, request: Request, db: AsyncSession = Depends(get_db)):
    """Create a new user account."""
    user_type = signup_data.get("user_type")

    if not user_type:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="user_type is required (1=Student, 2=Lawyer, 3=Corporate, 4=Other)",
        )

    # Validate and parse based on user type
    try:
        if user_type == UserTypeCode.STUDENT:
            validated_data = SignupStudent(**signup_data)
        elif user_type == UserTypeCode.LAWYER:
            validated_data = SignupLawyer(**signup_data)
        elif user_type == UserTypeCode.CORPORATE:
            validated_data = SignupCorporate(**signup_data)
        elif user_type == UserTypeCode.OTHER:
            validated_data = SignupOther(**signup_data)
        else:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid user_type. Must be 1-4",
            )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Validation error: {str(e)}",
        )

    # Check if email already exists
    existing_user = await get_user_by_email(db, validated_data.email)
    if existing_user:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Email already registered",
        )

    # Create user account
    new_user = User(
        email=validated_data.email,
        password=hash_password(validated_data.password),
        usertype=user_type,
    )
    db.add(new_user)
    await db.flush()

    # Create profile based on user type
    if user_type == UserTypeCode.STUDENT:
        profile = StudentRegistration(
            userid=new_user.userid,
            name=validated_data.name,
            mobile=validated_data.mobile,
            uniname=validated_data.uni_name,
            unimail=validated_data.uni_mail,
            graduationyear=validated_data.graduation_year,
        )
        profile_response = StudentResponse
        message = "Student account created successfully"

    elif user_type == UserTypeCode.LAWYER:
        profile = Lawyer(
            userid=new_user.userid,
            name=validated_data.name,
            mobile=validated_data.mobile,
            email=validated_data.lawyer_email,
            barid=validated_data.bar_id,
            city=validated_data.city,
        )
        profile_response = LawyerResponse
        message = "Lawyer account created successfully"

    elif user_type == UserTypeCode.CORPORATE:
        profile = Corporate(
            userid=new_user.userid,
            companyname=validated_data.company_name,
            mobile=validated_data.mobile,
            email=validated_data.company_email,
            registeredid=validated_data.registered_id,
            companysize=validated_data.company_size,
            city=validated_data.city,
        )
        profile_response = CorporateResponse
        message = "Corporate account created successfully"

    else:
        profile = OtherUser(
            userid=new_user.userid,
            name=validated_data.name,
            email=validated_data.other_email,
            professiontype=validated_data.profession_type,
        )
        profile_response = OtherUserResponse
        message = "Account created successfully"

    db.add(profile)
    await db.commit()
    await db.refresh(new_user)
    await db.refresh(profile)

    # Generate tokens
    access_token = create_access_token(
        data={"sub": new_user.email, "user_id": new_user.userid, "user_type": new_user.usertype}
    )
    refresh_token = create_refresh_token(
        data={"sub": new_user.email, "user_id": new_user.userid, "user_type": new_user.usertype}
    )

    # Create session
    user_agent = request.headers.get("user-agent", "Unknown")
    client_ip = request.client.host if request.client else None

    session = UserSession(
        userid=new_user.userid,
        ipaddress=client_ip,
        useragent=user_agent,
        sessiontoken=generate_session_token(),
        isactive=True,
        device=detect_device(user_agent),
    )
    db.add(session)
    await db.commit()

    return SignupResponse(
        message=message,
        access_token=access_token,
        refresh_token=refresh_token,
        token_type="bearer",
        user=UserResponse.model_validate(new_user),
        profile=profile_response.model_validate(profile),
    )


@router.post("/login", response_model=LoginResponse)
async def login(
    login_data: LoginRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
):
    """Authenticate user and return tokens."""
    user = await get_user_by_email(db, login_data.email)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not verify_password(login_data.password, user.password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    access_token = create_access_token(
        data={"sub": user.email, "user_id": user.userid, "user_type": user.usertype}
    )
    refresh_token = create_refresh_token(
        data={"sub": user.email, "user_id": user.userid, "user_type": user.usertype}
    )

    # Create session
    user_agent = request.headers.get("user-agent", "Unknown")
    client_ip = request.client.host if request.client else None

    session = UserSession(
        userid=user.userid,
        ipaddress=client_ip,
        useragent=user_agent,
        sessiontoken=generate_session_token(),
        isactive=True,
        device=detect_device(user_agent),
    )
    db.add(session)
    await db.commit()

    return LoginResponse(
        message="Login successful",
        access_token=access_token,
        refresh_token=refresh_token,
        token_type="bearer",
        user=UserResponse.model_validate(user),
    )


@router.post("/logout")
async def logout(request: Request, db: AsyncSession = Depends(get_db)):
    """Logout user and deactivate current session."""
    auth_header = request.headers.get("authorization")
    if not auth_header or not auth_header.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid authorization header",
        )

    token = auth_header.split(" ")[1]

    try:
        payload = jwt.decode(
            token, settings.jwt_secret_key, algorithms=[settings.jwt_algorithm]
        )
        user_id = payload.get("user_id")

        if not user_id:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid token",
            )

        result = await db.execute(
            select(UserSession).where(
                UserSession.userid == user_id,
                UserSession.isactive == True,
            )
        )
        sessions = result.scalars().all()

        for session in sessions:
            session.isactive = False
            session.logouttime = datetime.utcnow()

        await db.commit()

        return {"message": "Logged out successfully", "sessions_closed": len(sessions)}

    except jwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token has expired",
        )
    except jwt.PyJWTError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token",
        )


@router.get("/sessions")
async def get_user_sessions(request: Request, db: AsyncSession = Depends(get_db)):
    """Get all sessions for the current user."""
    auth_header = request.headers.get("authorization")
    if not auth_header or not auth_header.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid authorization header",
        )

    token = auth_header.split(" ")[1]

    try:
        payload = jwt.decode(
            token, settings.jwt_secret_key, algorithms=[settings.jwt_algorithm]
        )
        user_id = payload.get("user_id")

        if not user_id:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid token",
            )

        result = await db.execute(
            select(UserSession)
            .where(UserSession.userid == user_id)
            .order_by(UserSession.logintime.desc())
        )
        sessions = result.scalars().all()

        return {
            "user_id": user_id,
            "total_sessions": len(sessions),
            "sessions": [
                {
                    "session_id": s.sessionid,
                    "ip_address": s.ipaddress,
                    "device": s.device,
                    "user_agent": s.useragent,
                    "login_time": s.logintime.isoformat() if s.logintime else None,
                    "logout_time": s.logouttime.isoformat() if s.logouttime else None,
                    "is_active": s.isactive,
                    "country": s.country,
                    "city": s.city,
                }
                for s in sessions
            ],
        }

    except jwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token has expired",
        )
    except jwt.PyJWTError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token",
        )


@router.post("/refresh", response_model=RefreshTokenResponse)
async def refresh_token(request: RefreshTokenRequest, db: AsyncSession = Depends(get_db)):
    """Refresh access token using refresh token."""
    try:
        payload = jwt.decode(
            request.refresh_token,
            settings.jwt_secret_key,
            algorithms=[settings.jwt_algorithm],
        )
        email = payload.get("sub")
        user_id = payload.get("user_id")
        user_type = payload.get("user_type")

        if not email:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid refresh token",
            )

        # Verify user still exists
        user = await get_user_by_email(db, email)
        if not user:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="User not found",
            )

        # Generate new tokens
        new_access_token = create_access_token(
            data={"sub": email, "user_id": user_id, "user_type": user_type}
        )
        new_refresh_token = create_refresh_token(
            data={"sub": email, "user_id": user_id, "user_type": user_type}
        )

        return RefreshTokenResponse(
            message="Token refreshed successfully",
            access_token=new_access_token,
            refresh_token=new_refresh_token,
            token_type="bearer",
        )

    except jwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Refresh token has expired. Please login again.",
        )
    except jwt.PyJWTError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid refresh token",
        )


@router.get("/me")
async def get_current_user_profile(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Get current user profile."""
    user_data = {
        "userid": current_user.userid,
        "email": current_user.email,
        "usertype": current_user.usertype,
        "createdat": current_user.createdat.isoformat() if current_user.createdat else None,
    }

    # Get profile based on user type
    if current_user.usertype == UserTypeCode.STUDENT:
        result = await db.execute(
            select(StudentRegistration).where(StudentRegistration.userid == current_user.userid)
        )
        profile = result.scalar_one_or_none()
        if profile:
            user_data["profile"] = {
                "name": profile.name,
                "mobile": profile.mobile,
                "uni_name": profile.uniname,
                "graduation_year": profile.graduationyear,
            }

    elif current_user.usertype == UserTypeCode.LAWYER:
        result = await db.execute(
            select(Lawyer).where(Lawyer.userid == current_user.userid)
        )
        profile = result.scalar_one_or_none()
        if profile:
            user_data["profile"] = {
                "name": profile.name,
                "mobile": profile.mobile,
                "city": profile.city,
                "bar_id": profile.barid,
            }

    elif current_user.usertype == UserTypeCode.CORPORATE:
        result = await db.execute(
            select(Corporate).where(Corporate.userid == current_user.userid)
        )
        profile = result.scalar_one_or_none()
        if profile:
            user_data["profile"] = {
                "company_name": profile.companyname,
                "mobile": profile.mobile,
                "city": profile.city,
                "company_size": profile.companysize,
            }

    elif current_user.usertype == UserTypeCode.OTHER:
        result = await db.execute(
            select(OtherUser).where(OtherUser.userid == current_user.userid)
        )
        profile = result.scalar_one_or_none()
        if profile:
            user_data["profile"] = {
                "name": profile.name,
                "profession_type": profile.professiontype,
            }

    return user_data


@router.post("/avatar", response_model=UserResponse)
async def set_user_avatar(
    avatar_data: AvatarUpdateRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """
    Set the current user's avatar_id.

    - Accepts an integer between 1000 and 1014.
    - Stores it on the User record (no S3 URL logic here; URL can be built on the frontend).
    """
    # Extra safety check, even though Pydantic enforces it
    if avatar_data.avatar_id < 1000 or avatar_data.avatar_id > 1014:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="avatar_id must be between 1000 and 1014",
        )

    current_user.avatar_id = avatar_data.avatar_id
    db.add(current_user)
    await db.commit()
    await db.refresh(current_user)

    return UserResponse.model_validate(current_user)
