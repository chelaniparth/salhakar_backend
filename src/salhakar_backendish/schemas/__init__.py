"""Pydantic schemas for request/response validation."""

from .auth import (
    LoginRequest,
    LoginResponse,
    PhoneVerificationRequest,
    RefreshTokenRequest,
    RefreshTokenResponse,
    SignupCorporate,
    SignupLawyer,
    SignupOther,
    SignupResponse,
    SignupStudent,
    UserResponse,
    UserTypeCode,
    VerifyCodeRequest,
)
from .chat import (
    AIAssistantRequest,
    AIAssistantResponse,
    JudgmentSummaryRequest,
    JudgmentSummaryResponse,
    LawMappingSummaryRequest,
    LawMappingSummaryResponse,
)
from .search import (
    ElasticsearchJudgmentResult,
    ElasticsearchJudgmentSearchRequest,
    ElasticsearchJudgmentSearchResponse,
)

__all__ = [
    # Auth
    "LoginRequest",
    "LoginResponse",
    "PhoneVerificationRequest",
    "RefreshTokenRequest",
    "RefreshTokenResponse",
    "SignupCorporate",
    "SignupLawyer",
    "SignupOther",
    "SignupResponse",
    "SignupStudent",
    "UserResponse",
    "UserTypeCode",
    "VerifyCodeRequest",
    # Chat
    "AIAssistantRequest",
    "AIAssistantResponse",
    "JudgmentSummaryRequest",
    "JudgmentSummaryResponse",
    "LawMappingSummaryRequest",
    "LawMappingSummaryResponse",
    # Search
    "ElasticsearchJudgmentResult",
    "ElasticsearchJudgmentSearchRequest",
    "ElasticsearchJudgmentSearchResponse",
]
