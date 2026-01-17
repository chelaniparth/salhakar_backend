"""Feedback routes - summary and chat feedback endpoints."""

from enum import Enum
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import select, func, and_, Integer
from sqlalchemy.ext.asyncio import AsyncSession

from ..core.database import get_db
from ..core.security import get_current_user, get_current_user_optional
from ..models import User, SummaryFeedback, ChatFeedback, ChatMessage

router = APIRouter(prefix="/api/feedback", tags=["Feedback"])


# ===== Pydantic Models =====


class RatingType(str, Enum):
    """Valid rating types."""
    THUMBS_UP = "thumbs_up"
    THUMBS_DOWN = "thumbs_down"


class ReferenceType(str, Enum):
    """Valid reference types for summaries."""
    JUDGEMENT = "judgement"
    BNS_IPC = "bns_ipc"
    BSA_IEA = "bsa_iea"
    BNSS_CRPC = "bnss_crpc"
    CENTRAL_ACT = "central_act"
    STATE_ACT = "state_act"


class SummaryFeedbackSubmit(BaseModel):
    """Request model for submitting summary feedback."""
    reference_type: ReferenceType = Field(..., description="Type of content")
    reference_id: int = Field(..., gt=0, description="ID of the judgement/act/mapping")
    rating: Optional[RatingType] = Field(None, description="thumbs_up or thumbs_down")
    feedback_text: Optional[str] = Field(None, max_length=2000, description="Optional feedback text")


class ChatFeedbackSubmit(BaseModel):
    """Request model for submitting chat feedback."""
    message_id: int = Field(..., gt=0, description="ID of the assistant message")
    rating: Optional[RatingType] = Field(None, description="thumbs_up or thumbs_down")
    feedback_text: Optional[str] = Field(None, max_length=2000, description="Optional feedback text")


# ===== Summary Feedback Endpoints =====


@router.post("/summary", status_code=201)
async def submit_summary_feedback(
    feedback: SummaryFeedbackSubmit,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    """
    Submit feedback on an AI-generated summary.

    - **reference_type**: Type of content (judgement, bns_ipc, bsa_iea, bnss_crpc, central_act, state_act)
    - **reference_id**: ID of the specific item
    - **rating**: thumbs_up or thumbs_down (optional)
    - **feedback_text**: Written review/comment (optional)

    Note: At least one of rating or feedback_text must be provided.
    One user can only submit one feedback per item (will update if exists).
    """
    if not feedback.rating and not feedback.feedback_text:
        raise HTTPException(
            status_code=400,
            detail="Either rating or feedback_text must be provided"
        )

    try:
        # Check if user already has feedback for this item
        result = await db.execute(
            select(SummaryFeedback).where(
                and_(
                    SummaryFeedback.user_id == current_user.userid,
                    SummaryFeedback.reference_type == feedback.reference_type.value,
                    SummaryFeedback.reference_id == feedback.reference_id
                )
            )
        )
        existing_feedback = result.scalar_one_or_none()

        if existing_feedback:
            # Update existing feedback
            if feedback.rating:
                existing_feedback.rating = feedback.rating.value
            if feedback.feedback_text is not None:
                existing_feedback.feedback_text = feedback.feedback_text

            await db.commit()
            await db.refresh(existing_feedback)

            return {
                "status": "updated",
                "message": "Feedback updated successfully",
                "feedback_id": existing_feedback.id,
                "data": {
                    "id": existing_feedback.id,
                    "reference_type": existing_feedback.reference_type,
                    "reference_id": existing_feedback.reference_id,
                    "rating": existing_feedback.rating,
                    "feedback_text": existing_feedback.feedback_text,
                    "created_at": existing_feedback.created_at.isoformat(),
                    "updated_at": existing_feedback.updated_at.isoformat() if existing_feedback.updated_at else None
                }
            }
        else:
            # Create new feedback
            new_feedback = SummaryFeedback(
                user_id=current_user.userid,
                reference_type=feedback.reference_type.value,
                reference_id=feedback.reference_id,
                rating=feedback.rating.value if feedback.rating else None,
                feedback_text=feedback.feedback_text
            )

            db.add(new_feedback)
            await db.commit()
            await db.refresh(new_feedback)

            return {
                "status": "created",
                "message": "Feedback submitted successfully",
                "feedback_id": new_feedback.id,
                "data": {
                    "id": new_feedback.id,
                    "reference_type": new_feedback.reference_type,
                    "reference_id": new_feedback.reference_id,
                    "rating": new_feedback.rating,
                    "feedback_text": new_feedback.feedback_text,
                    "created_at": new_feedback.created_at.isoformat(),
                    "updated_at": new_feedback.updated_at.isoformat() if new_feedback.updated_at else None
                }
            }

    except Exception as e:
        await db.rollback()
        raise HTTPException(status_code=500, detail=f"Failed to submit feedback: {str(e)}")


@router.get("/summary/user/me")
async def get_my_summary_feedback(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    reference_type: Optional[ReferenceType] = None,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    """Get all feedback submitted by the current user."""
    try:
        query = select(SummaryFeedback).where(
            SummaryFeedback.user_id == current_user.userid
        )

        if reference_type:
            query = query.where(SummaryFeedback.reference_type == reference_type.value)

        # Get total count
        count_result = await db.execute(
            select(func.count()).select_from(query.subquery())
        )
        total_count = count_result.scalar()

        # Get paginated results
        query = query.order_by(SummaryFeedback.created_at.desc()).limit(limit).offset(offset)
        result = await db.execute(query)
        feedbacks = result.scalars().all()

        return {
            "total_count": total_count,
            "limit": limit,
            "offset": offset,
            "has_more": (offset + limit) < total_count,
            "feedback": [
                {
                    "id": f.id,
                    "reference_type": f.reference_type,
                    "reference_id": f.reference_id,
                    "rating": f.rating,
                    "feedback_text": f.feedback_text,
                    "created_at": f.created_at.isoformat(),
                    "updated_at": f.updated_at.isoformat() if f.updated_at else None
                }
                for f in feedbacks
            ]
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to fetch feedback: {str(e)}")


@router.get("/summary/{reference_type}/{reference_id}")
async def get_summary_feedback(
    reference_type: ReferenceType,
    reference_id: int,
    db: AsyncSession = Depends(get_db),
    current_user: Optional[User] = Depends(get_current_user_optional),
) -> Dict[str, Any]:
    """
    Get feedback for a specific summary.

    Returns:
    - User's own feedback (if authenticated)
    - Aggregate statistics (thumbs up/down counts)
    """
    try:
        # Get user's own feedback
        user_feedback = None
        if current_user:
            result = await db.execute(
                select(SummaryFeedback).where(
                    and_(
                        SummaryFeedback.user_id == current_user.userid,
                        SummaryFeedback.reference_type == reference_type.value,
                        SummaryFeedback.reference_id == reference_id
                    )
                )
            )
            feedback = result.scalar_one_or_none()
            if feedback:
                user_feedback = {
                    "id": feedback.id,
                    "rating": feedback.rating,
                    "feedback_text": feedback.feedback_text,
                    "created_at": feedback.created_at.isoformat(),
                    "updated_at": feedback.updated_at.isoformat() if feedback.updated_at else None
                }

        # Get aggregate statistics
        result = await db.execute(
            select(
                func.count(SummaryFeedback.id).label("total_feedback"),
                func.sum(
                    func.cast(SummaryFeedback.rating == "thumbs_up", Integer)
                ).label("thumbs_up_count"),
                func.sum(
                    func.cast(SummaryFeedback.rating == "thumbs_down", Integer)
                ).label("thumbs_down_count")
            ).where(
                and_(
                    SummaryFeedback.reference_type == reference_type.value,
                    SummaryFeedback.reference_id == reference_id
                )
            )
        )
        stats = result.one()

        return {
            "reference_type": reference_type.value,
            "reference_id": reference_id,
            "user_feedback": user_feedback,
            "statistics": {
                "total_feedback": stats.total_feedback or 0,
                "thumbs_up_count": stats.thumbs_up_count or 0,
                "thumbs_down_count": stats.thumbs_down_count or 0
            }
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to fetch feedback: {str(e)}")


@router.delete("/summary/{feedback_id}")
async def delete_summary_feedback(
    feedback_id: int,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> Dict[str, str]:
    """Delete a summary feedback. Only the user who created it can delete it."""
    try:
        result = await db.execute(
            select(SummaryFeedback).where(
                and_(
                    SummaryFeedback.id == feedback_id,
                    SummaryFeedback.user_id == current_user.userid
                )
            )
        )
        feedback = result.scalar_one_or_none()

        if not feedback:
            raise HTTPException(status_code=404, detail="Feedback not found or unauthorized")

        await db.delete(feedback)
        await db.commit()

        return {"status": "success", "message": "Feedback deleted successfully"}

    except HTTPException:
        raise
    except Exception as e:
        await db.rollback()
        raise HTTPException(status_code=500, detail=f"Failed to delete feedback: {str(e)}")


# ===== Chat Feedback Endpoints =====


@router.post("/chat", status_code=201)
async def submit_chat_feedback(
    feedback: ChatFeedbackSubmit,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    """
    Submit feedback on a chatbot response.

    - **message_id**: ID of the assistant's message
    - **rating**: thumbs_up or thumbs_down (optional)
    - **feedback_text**: Written review/comment (optional)

    Note: At least one of rating or feedback_text must be provided.
    """
    if not feedback.rating and not feedback.feedback_text:
        raise HTTPException(
            status_code=400,
            detail="Either rating or feedback_text must be provided"
        )

    try:
        # Verify message exists and is an assistant message
        result = await db.execute(
            select(ChatMessage).where(ChatMessage.id == feedback.message_id)
        )
        message = result.scalar_one_or_none()

        if not message:
            raise HTTPException(status_code=404, detail="Message not found")

        if message.role != "assistant":
            raise HTTPException(status_code=400, detail="Can only provide feedback on assistant messages")

        # Check if user already has feedback for this message
        result = await db.execute(
            select(ChatFeedback).where(
                and_(
                    ChatFeedback.user_id == current_user.userid,
                    ChatFeedback.message_id == feedback.message_id
                )
            )
        )
        existing_feedback = result.scalar_one_or_none()

        if existing_feedback:
            # Update existing feedback
            if feedback.rating:
                existing_feedback.rating = feedback.rating.value
            if feedback.feedback_text is not None:
                existing_feedback.feedback_text = feedback.feedback_text

            await db.commit()
            await db.refresh(existing_feedback)

            return {
                "status": "updated",
                "message": "Feedback updated successfully",
                "feedback_id": existing_feedback.id,
                "data": {
                    "id": existing_feedback.id,
                    "message_id": existing_feedback.message_id,
                    "rating": existing_feedback.rating,
                    "feedback_text": existing_feedback.feedback_text,
                    "created_at": existing_feedback.created_at.isoformat()
                }
            }
        else:
            # Create new feedback
            new_feedback = ChatFeedback(
                user_id=current_user.userid,
                message_id=feedback.message_id,
                rating=feedback.rating.value if feedback.rating else None,
                feedback_text=feedback.feedback_text
            )

            db.add(new_feedback)
            await db.commit()
            await db.refresh(new_feedback)

            return {
                "status": "created",
                "message": "Feedback submitted successfully",
                "feedback_id": new_feedback.id,
                "data": {
                    "id": new_feedback.id,
                    "message_id": new_feedback.message_id,
                    "rating": new_feedback.rating,
                    "feedback_text": new_feedback.feedback_text,
                    "created_at": new_feedback.created_at.isoformat()
                }
            }

    except HTTPException:
        raise
    except Exception as e:
        await db.rollback()
        raise HTTPException(status_code=500, detail=f"Failed to submit feedback: {str(e)}")


@router.get("/chat/message/{message_id}")
async def get_chat_message_feedback(
    message_id: int,
    db: AsyncSession = Depends(get_db),
    current_user: Optional[User] = Depends(get_current_user_optional),
) -> Dict[str, Any]:
    """Get feedback for a specific chat message. Returns user's own feedback if authenticated."""
    try:
        user_feedback = None
        if current_user:
            result = await db.execute(
                select(ChatFeedback).where(
                    and_(
                        ChatFeedback.user_id == current_user.userid,
                        ChatFeedback.message_id == message_id
                    )
                )
            )
            feedback = result.scalar_one_or_none()
            if feedback:
                user_feedback = {
                    "id": feedback.id,
                    "rating": feedback.rating,
                    "feedback_text": feedback.feedback_text,
                    "created_at": feedback.created_at.isoformat()
                }

        return {
            "message_id": message_id,
            "user_feedback": user_feedback
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to fetch feedback: {str(e)}")


@router.get("/chat/user/me")
async def get_my_chat_feedback(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> Dict[str, Any]:
    """Get all chat feedback submitted by the current user."""
    try:
        # Get total count
        count_result = await db.execute(
            select(func.count(ChatFeedback.id)).where(
                ChatFeedback.user_id == current_user.userid
            )
        )
        total_count = count_result.scalar()

        # Get paginated results
        result = await db.execute(
            select(ChatFeedback)
            .where(ChatFeedback.user_id == current_user.userid)
            .order_by(ChatFeedback.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        feedbacks = result.scalars().all()

        return {
            "total_count": total_count,
            "limit": limit,
            "offset": offset,
            "has_more": (offset + limit) < total_count,
            "feedback": [
                {
                    "id": f.id,
                    "message_id": f.message_id,
                    "rating": f.rating,
                    "feedback_text": f.feedback_text,
                    "created_at": f.created_at.isoformat()
                }
                for f in feedbacks
            ]
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to fetch feedback: {str(e)}")


@router.delete("/chat/{feedback_id}")
async def delete_chat_feedback(
    feedback_id: int,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> Dict[str, str]:
    """Delete a chat feedback. Only the user who created it can delete it."""
    try:
        result = await db.execute(
            select(ChatFeedback).where(
                and_(
                    ChatFeedback.id == feedback_id,
                    ChatFeedback.user_id == current_user.userid
                )
            )
        )
        feedback = result.scalar_one_or_none()

        if not feedback:
            raise HTTPException(status_code=404, detail="Feedback not found or unauthorized")

        await db.delete(feedback)
        await db.commit()

        return {"status": "success", "message": "Feedback deleted successfully"}

    except HTTPException:
        raise
    except Exception as e:
        await db.rollback()
        raise HTTPException(status_code=500, detail=f"Failed to delete feedback: {str(e)}")


# ===== Analytics Endpoints =====


@router.get("/stats/summary")
async def get_summary_feedback_stats(
    reference_type: Optional[ReferenceType] = None,
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """Get overall statistics for summary feedback."""
    try:
        query = select(
            SummaryFeedback.reference_type,
            func.count(SummaryFeedback.id).label("total_feedback"),
            func.sum(
                func.cast(SummaryFeedback.rating == "thumbs_up", Integer)
            ).label("thumbs_up_count"),
            func.sum(
                func.cast(SummaryFeedback.rating == "thumbs_down", Integer)
            ).label("thumbs_down_count")
        )

        if reference_type:
            query = query.where(SummaryFeedback.reference_type == reference_type.value)

        query = query.group_by(SummaryFeedback.reference_type)

        result = await db.execute(query)
        stats = result.all()

        return {
            "statistics": [
                {
                    "reference_type": row.reference_type,
                    "total_feedback": row.total_feedback or 0,
                    "thumbs_up_count": row.thumbs_up_count or 0,
                    "thumbs_down_count": row.thumbs_down_count or 0,
                    "positive_ratio": round(
                        (row.thumbs_up_count or 0) / (row.total_feedback or 1) * 100, 2
                    )
                }
                for row in stats
            ]
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to fetch statistics: {str(e)}")


@router.get("/stats/chat")
async def get_chat_feedback_stats(
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """Get overall statistics for chat feedback."""
    try:
        result = await db.execute(
            select(
                func.count(ChatFeedback.id).label("total_feedback"),
                func.sum(
                    func.cast(ChatFeedback.rating == "thumbs_up", Integer)
                ).label("thumbs_up_count"),
                func.sum(
                    func.cast(ChatFeedback.rating == "thumbs_down", Integer)
                ).label("thumbs_down_count")
            )
        )
        stats = result.one()

        total = stats.total_feedback or 0
        thumbs_up = stats.thumbs_up_count or 0
        thumbs_down = stats.thumbs_down_count or 0

        return {
            "total_feedback": total,
            "thumbs_up_count": thumbs_up,
            "thumbs_down_count": thumbs_down,
            "positive_ratio": round(thumbs_up / total * 100, 2) if total > 0 else 0
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to fetch statistics: {str(e)}")
