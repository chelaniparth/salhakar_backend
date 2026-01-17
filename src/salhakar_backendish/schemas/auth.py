"""Authentication-related Pydantic schemas."""

import re
from datetime import datetime
from typing import Optional, Union

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator


class UserTypeCode:
    """User type constants."""

    STUDENT = 1
    LAWYER = 2
    CORPORATE = 3
    OTHER = 4


# ===== REQUEST SCHEMAS =====


class SignupBase(BaseModel):
    """Base signup model shared by all user types."""

    email: EmailStr = Field(..., description="User's unique email address")
    password: str = Field(..., min_length=8, description="User's password (will be hashed)")
    user_type: int = Field(
        ..., description="Account type: 1=Student, 2=Lawyer, 3=Corporate, 4=Other"
    )

    @field_validator("password")
    @classmethod
    def validate_password(cls, v: str) -> str:
        """Validate password complexity requirements."""
        if len(v) < 8:
            raise ValueError("Password must be at least 8 characters long")
        if len(v.encode("utf-8")) > 72:
            raise ValueError("Password is too long (max 72 bytes)")
        if not re.search(r"[A-Z]", v):
            raise ValueError("Password must contain at least one uppercase letter")
        if not re.search(r"[a-z]", v):
            raise ValueError("Password must contain at least one lowercase letter")
        if not re.search(r"\d", v):
            raise ValueError("Password must contain at least one number")
        if not re.search(r'[!@#$%^&*(),.?":{}|<>]', v):
            raise ValueError(
                'Password must contain at least one special character (!@#$%^&*(),.?":{}|<>)'
            )
        return v


class SignupStudent(SignupBase):
    """Student registration model."""

    user_type: int = Field(UserTypeCode.STUDENT, description="Must be 1 for Student")
    name: str = Field(..., description="Student's full name")
    mobile: Optional[str] = Field(None, description="Student's mobile number")
    uni_name: Optional[str] = Field(None, description="Name of university or college")
    uni_mail: Optional[EmailStr] = Field(None, description="University email address")
    graduation_year: Optional[int] = Field(
        None, description="Year the student expects to graduate"
    )


class SignupLawyer(SignupBase):
    """Lawyer signup model."""

    user_type: int = Field(UserTypeCode.LAWYER, description="Must be 2 for Lawyer")
    name: str = Field(..., description="Lawyer's full name")
    mobile: Optional[str] = Field(None, description="Lawyer's mobile phone")
    lawyer_email: Optional[EmailStr] = Field(
        None, description="Lawyer's additional email (separate from login email)"
    )
    city: Optional[str] = Field(None, description="Lawyer's city")
    bar_id: Optional[str] = Field(None, description="Bar registration ID")


class SignupCorporate(SignupBase):
    """Corporate signup model."""

    user_type: int = Field(UserTypeCode.CORPORATE, description="Must be 3 for Corporate")
    company_name: str = Field(..., description="Name of the company")
    mobile: Optional[str] = Field(None, description="Company's mobile/contact number")
    company_email: Optional[EmailStr] = Field(
        None, description="Company's additional email (separate from login email)"
    )
    city: Optional[str] = Field(None, description="Company's city")
    registered_id: Optional[str] = Field(None, description="Company registration ID")
    company_size: Optional[str] = Field(
        None, description="Company size (e.g., 0-15, 5-10, 16-20, 20+)"
    )


class SignupOther(SignupBase):
    """Other user signup model."""

    user_type: int = Field(UserTypeCode.OTHER, description="Must be 4 for Other user")
    name: str = Field(..., description="Other user's name")
    other_email: Optional[EmailStr] = Field(
        None, description="Other user's additional email (separate from login email)"
    )
    profession_type: Optional[str] = Field(
        None, description="Custom profession description or type"
    )


SignupUserUnion = Union[SignupStudent, SignupLawyer, SignupCorporate, SignupOther]


class LoginRequest(BaseModel):
    """Login request model."""

    email: EmailStr = Field(..., description="User's email for login")
    password: str = Field(..., min_length=8, description="User's password for login")


class PhoneVerificationRequest(BaseModel):
    """Request model for sending verification code."""

    phone_number: str = Field(
        ..., description="Phone number to send verification code to (with country code)"
    )


class VerifyCodeRequest(BaseModel):
    """Request model for verifying phone number with code."""

    phone_number: str = Field(..., description="Phone number that received the code")
    code: str = Field(..., description="6-digit verification code")


class RefreshTokenRequest(BaseModel):
    """Request model for refreshing access tokens."""

    refresh_token: str = Field(
        ..., description="Valid refresh token to exchange for new access token"
    )


# ===== RESPONSE SCHEMAS =====


class UserResponse(BaseModel):
    """Response model for user data."""

    model_config = ConfigDict(from_attributes=True)

    userid: int
    email: EmailStr
    usertype: int
    createdat: datetime
    avatar_id: Optional[int] = None


class StudentResponse(BaseModel):
    """Response model for student profile data."""

    model_config = ConfigDict(from_attributes=True)

    studentid: int
    userid: int
    name: str
    mobile: Optional[str] = None
    uniname: Optional[str] = None
    unimail: Optional[str] = None
    graduationyear: Optional[int] = None


class LawyerResponse(BaseModel):
    """Response model for lawyer profile data."""

    model_config = ConfigDict(from_attributes=True)

    lawyerid: int
    userid: int
    name: str
    mobile: Optional[str] = None
    email: Optional[str] = None
    city: Optional[str] = None
    barid: Optional[str] = None


class CorporateResponse(BaseModel):
    """Response model for corporate profile data."""

    model_config = ConfigDict(from_attributes=True)

    corporateid: int
    userid: int
    companyname: str
    mobile: Optional[str] = None
    email: Optional[str] = None
    registeredid: Optional[str] = None
    city: Optional[str] = None
    companysize: Optional[str] = None


class OtherUserResponse(BaseModel):
    """Response model for other user profile data."""

    model_config = ConfigDict(from_attributes=True)

    otheruserid: int
    userid: int
    name: str
    email: Optional[str] = None
    professiontype: Optional[str] = None


class SignupResponse(BaseModel):
    """Response after successful signup."""

    message: str
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    user: UserResponse
    profile: Union[StudentResponse, LawyerResponse, CorporateResponse, OtherUserResponse]


class LoginResponse(BaseModel):
    """Response after successful login."""

    message: str
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    user: UserResponse


class RefreshTokenResponse(BaseModel):
    """Response model for token refresh."""

    message: str
    access_token: str
    refresh_token: str
    token_type: str = "bearer"


class SessionResponse(BaseModel):
    """Response model for session data."""

    model_config = ConfigDict(from_attributes=True)

    sessionid: int
    userid: int
    ipaddress: Optional[str] = None
    useragent: Optional[str] = None
    logintime: datetime
    logouttime: Optional[datetime] = None
    isactive: bool
    country: Optional[str] = None
    city: Optional[str] = None
    device: Optional[str] = None


class UserSessionInfo(BaseModel):
    """Simplified user session information."""

    user_id: int
    email: EmailStr
    user_type: int
    name: Optional[str] = None
    company_name: Optional[str] = None
    profession_type: Optional[str] = None
    is_active: Optional[bool] = True
