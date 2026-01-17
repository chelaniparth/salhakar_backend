"""User routes - profile and user management endpoints."""

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select, func, and_
from sqlalchemy.ext.asyncio import AsyncSession

from ..core.database import get_db
from ..core.security import get_current_user
from ..models import (
    User,
    UserType,
    StudentRegistration,
    Lawyer,
    Corporate,
    OtherUser,
    UserBookmarkedJudgements,
    UserBookmarkedActs,
    UserBookmarkedMappings,
    Note,
    Folder,
    BookmarkFolder,
    Calendar,
)

router = APIRouter(prefix="/api", tags=["User"])


@router.get("/user/profile")
async def get_user_profile(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """
    Get comprehensive user profile information including:
    - Basic user info (email, user type, account creation date)
    - User type specific profile (Student/Lawyer/Corporate/OtherUser)
    - Statistics (bookmarks, notes, folders, calendar events)
    """
    try:
        # Get user type name
        user_type_result = await db.execute(
            select(UserType).where(UserType.typecode == current_user.usertype)
        )
        user_type = user_type_result.scalar_one_or_none()
        user_type_name = user_type.typename if user_type else None

        # Get user-specific profile based on user type
        profile_data = None
        if current_user.usertype == 1:  # Student
            result = await db.execute(
                select(StudentRegistration).where(
                    StudentRegistration.userid == current_user.userid
                )
            )
            student = result.scalar_one_or_none()
            if student:
                profile_data = {
                    "name": student.name,
                    "mobile": student.mobile,
                    "university_name": student.uniname,
                    "university_email": student.unimail,
                    "graduation_year": student.graduationyear,
                }
        elif current_user.usertype == 2:  # Lawyer
            result = await db.execute(
                select(Lawyer).where(Lawyer.userid == current_user.userid)
            )
            lawyer = result.scalar_one_or_none()
            if lawyer:
                profile_data = {
                    "name": lawyer.name,
                    "mobile": lawyer.mobile,
                    "email": lawyer.email,
                    "city": lawyer.city,
                    "bar_id": lawyer.barid,
                }
        elif current_user.usertype == 3:  # Corporate
            result = await db.execute(
                select(Corporate).where(Corporate.userid == current_user.userid)
            )
            corporate = result.scalar_one_or_none()
            if corporate:
                profile_data = {
                    "company_name": corporate.companyname,
                    "mobile": corporate.mobile,
                    "email": corporate.email,
                    "city": corporate.city,
                    "registered_id": corporate.registeredid,
                    "company_size": corporate.companysize,
                }
        elif current_user.usertype == 4:  # OtherUser
            result = await db.execute(
                select(OtherUser).where(OtherUser.userid == current_user.userid)
            )
            other_user = result.scalar_one_or_none()
            if other_user:
                profile_data = {
                    "name": other_user.name,
                    "email": other_user.email,
                    "profession_type": other_user.professiontype,
                }

        # Get statistics - Bookmarks
        judgement_bookmarks_result = await db.execute(
            select(func.count(UserBookmarkedJudgements.id)).where(
                UserBookmarkedJudgements.user_id == current_user.userid
            )
        )
        judgement_bookmarks_count = judgement_bookmarks_result.scalar() or 0

        central_act_bookmarks_result = await db.execute(
            select(func.count(UserBookmarkedActs.id)).where(
                and_(
                    UserBookmarkedActs.user_id == current_user.userid,
                    UserBookmarkedActs.act_type == "central",
                )
            )
        )
        central_act_bookmarks_count = central_act_bookmarks_result.scalar() or 0

        state_act_bookmarks_result = await db.execute(
            select(func.count(UserBookmarkedActs.id)).where(
                and_(
                    UserBookmarkedActs.user_id == current_user.userid,
                    UserBookmarkedActs.act_type == "state",
                )
            )
        )
        state_act_bookmarks_count = state_act_bookmarks_result.scalar() or 0

        mapping_bookmarks_result = await db.execute(
            select(func.count(UserBookmarkedMappings.id)).where(
                UserBookmarkedMappings.user_id == current_user.userid
            )
        )
        mapping_bookmarks_count = mapping_bookmarks_result.scalar() or 0

        # Get statistics - Notes
        notes_result = await db.execute(
            select(func.count(Note.id)).where(Note.user_id == current_user.userid)
        )
        notes_count = notes_result.scalar() or 0

        # Get statistics - Folders
        note_folders_result = await db.execute(
            select(func.count(Folder.id)).where(Folder.user_id == current_user.userid)
        )
        note_folders_count = note_folders_result.scalar() or 0

        bookmark_folders_result = await db.execute(
            select(func.count(BookmarkFolder.id)).where(
                BookmarkFolder.user_id == current_user.userid
            )
        )
        bookmark_folders_count = bookmark_folders_result.scalar() or 0

        # Get statistics - Calendar events
        try:
            calendar_events_result = await db.execute(select(func.count(Calendar.id)))
            calendar_count = calendar_events_result.scalar() or 0
        except Exception:
            calendar_count = 0

        # Compile statistics
        statistics = {
            "bookmarks": {
                "total": (
                    judgement_bookmarks_count
                    + central_act_bookmarks_count
                    + state_act_bookmarks_count
                    + mapping_bookmarks_count
                ),
                "judgements": judgement_bookmarks_count,
                "central_acts": central_act_bookmarks_count,
                "state_acts": state_act_bookmarks_count,
                "mappings": mapping_bookmarks_count,
            },
            "notes": notes_count,
            "folders": {
                "notes": note_folders_count,
                "bookmarks": bookmark_folders_count,
                "total": note_folders_count + bookmark_folders_count,
            },
            "calendar_events": calendar_count,
        }

        # Build response
        return {
            "user": {
                "id": current_user.userid,
                "email": current_user.email,
                "user_type": current_user.usertype,
                "user_type_name": user_type_name,
                "created_at": (
                    current_user.createdat.isoformat() if current_user.createdat else None
                ),
            },
            "profile": profile_data,
            "statistics": statistics,
        }

    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Error fetching user profile: {str(e)}"
        )


@router.get("/profile")
async def get_profile_alias(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """
    Alias for /user/profile endpoint.
    Get comprehensive user profile information.
    """
    return await get_user_profile(current_user=current_user, db=db)


@router.get("/folders/count")
async def get_folder_counts(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Get folder counts for the current user."""
    bookmark_count = await db.execute(
        select(func.count(BookmarkFolder.id)).where(
            BookmarkFolder.user_id == current_user.userid
        )
    )
    note_count = await db.execute(
        select(func.count(Folder.id)).where(
            Folder.user_id == current_user.userid
        )
    )

    return {
        "bookmark_folders": bookmark_count.scalar() or 0,
        "note_folders": note_count.scalar() or 0,
    }


@router.get("/avatars")
async def get_available_avatars():
    """
    Return a list of available avatar options (IDs 1000-1014).
    These correspond to pre-uploaded avatar images.
    """
    avatars = []
    for avatar_id in range(1000, 1015):
        avatars.append({
            "id": avatar_id,
            "name": f"Avatar {avatar_id - 999}",
        })
    return {"avatars": avatars}


