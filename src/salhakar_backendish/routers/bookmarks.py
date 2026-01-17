"""Bookmarks routes - manage user bookmarks for judgments, acts, and mappings."""

from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Body, Depends, HTTPException, Query
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from ..core.database import get_db
from ..core.security import get_current_user
from sqlalchemy import and_

from ..models import (
    BookmarkFolder,
    User,
    UserBookmarkedActs,
    UserBookmarkedJudgements,
    UserBookmarkedMappings,
    IndianJudgements,
    CentralActs,
    StateActs,
    BnsIpcEnhanced,
    BsaIeaEnhanced,
    BnssCrpcEnhanced,
)

router = APIRouter(prefix="/api/bookmarks", tags=["Bookmarks"])


# ===== Bookmark Folders =====


@router.post("/folders")
async def create_bookmark_folder(
    payload: dict = Body(...),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Create a new bookmark folder."""
    try:
        name = payload.get("name")
        if not name or not name.strip():
            raise HTTPException(status_code=400, detail="Folder name is required")
        
        name = name.strip()
        if len(name) > 100:
            raise HTTPException(status_code=400, detail="Folder name must be 100 characters or less")

        # Check if folder with same name exists
        result = await db.execute(
            select(BookmarkFolder).where(
                and_(
                    BookmarkFolder.user_id == current_user.userid,
                    BookmarkFolder.name == name,
                )
            )
        )
        existing = result.scalar_one_or_none()
        if existing:
            raise HTTPException(status_code=400, detail="Folder with this name already exists")

        folder = BookmarkFolder(user_id=current_user.userid, name=name)
        db.add(folder)
        await db.commit()
        await db.refresh(folder)

        return {
            "id": folder.id,
            "name": folder.name,
            "created_at": folder.created_at.isoformat() if folder.created_at else None,
        }

    except HTTPException:
        raise
    except Exception as e:
        await db.rollback()
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/folders")
async def get_bookmark_folders(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Get all bookmark folders for the current user with bookmark counts."""
    try:
        result = await db.execute(
            select(BookmarkFolder)
            .where(BookmarkFolder.user_id == current_user.userid)
            .order_by(BookmarkFolder.created_at.desc())
        )
        folders = result.scalars().all()

        # Get bookmark counts for each folder
        folders_with_counts = []
        for folder in folders:
            # Count judgement bookmarks
            judgement_count = await db.execute(
                select(func.count(UserBookmarkedJudgements.id))
                .where(UserBookmarkedJudgements.folder_id == folder.id)
            )
            # Count act bookmarks
            act_count = await db.execute(
                select(func.count(UserBookmarkedActs.id))
                .where(UserBookmarkedActs.folder_id == folder.id)
            )
            # Count mapping bookmarks
            mapping_count = await db.execute(
                select(func.count(UserBookmarkedMappings.id))
                .where(UserBookmarkedMappings.folder_id == folder.id)
            )
            
            total_count = (
                (judgement_count.scalar() or 0) +
                (act_count.scalar() or 0) +
                (mapping_count.scalar() or 0)
            )

            folders_with_counts.append({
                "id": folder.id,
                "name": folder.name,
                "bookmark_count": total_count,
                "created_at": folder.created_at.isoformat() if folder.created_at else None,
                "updated_at": folder.updated_at.isoformat() if folder.updated_at else None,
            })

        return {"folders": folders_with_counts}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.put("/folders/{folder_id}")
async def update_bookmark_folder(
    folder_id: int,
    payload: dict = Body(...),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Update a bookmark folder name."""
    try:
        name = payload.get("name")
        if not name or not name.strip():
            raise HTTPException(status_code=400, detail="Folder name is required")
        
        name = name.strip()
        if len(name) > 100:
            raise HTTPException(status_code=400, detail="Folder name must be 100 characters or less")

        # Check if folder exists and belongs to user
        result = await db.execute(
            select(BookmarkFolder).where(
                and_(
                    BookmarkFolder.id == folder_id,
                    BookmarkFolder.user_id == current_user.userid,
                )
            )
        )
        folder = result.scalar_one_or_none()

        if not folder:
            raise HTTPException(status_code=404, detail="Folder not found")

        # Check for duplicate name
        existing = await db.execute(
            select(BookmarkFolder).where(
                and_(
                    BookmarkFolder.user_id == current_user.userid,
                    BookmarkFolder.name == name,
                    BookmarkFolder.id != folder_id,
                )
            )
        )
        if existing.scalar_one_or_none():
            raise HTTPException(status_code=400, detail="Folder with this name already exists")

        folder.name = name
        await db.commit()
        await db.refresh(folder)

        return {
            "id": folder.id,
            "name": folder.name,
            "updated_at": folder.updated_at.isoformat() if folder.updated_at else None,
        }

    except HTTPException:
        raise
    except Exception as e:
        await db.rollback()
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/folders/{folder_id}")
async def delete_bookmark_folder(
    folder_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Delete a bookmark folder."""
    try:
        # Check if folder exists and belongs to user
        result = await db.execute(
            select(BookmarkFolder).where(
                and_(
                    BookmarkFolder.id == folder_id,
                    BookmarkFolder.user_id == current_user.userid,
                )
            )
        )
        folder = result.scalar_one_or_none()

        if not folder:
            raise HTTPException(status_code=404, detail="Folder not found")

        await db.delete(folder)
        await db.commit()

        return {"message": "Folder deleted successfully"}

    except HTTPException:
        raise
    except Exception as e:
        await db.rollback()
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/folders/{folder_id}")
async def get_bookmark_folder_contents(
    folder_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    limit: int = Query(50, ge=1, le=100),
    offset: int = Query(0, ge=0),
):
    """Get all bookmarks in a specific folder with item details."""
    # Verify folder exists and belongs to user
    result = await db.execute(
        select(BookmarkFolder).where(
            and_(
                BookmarkFolder.id == folder_id,
                BookmarkFolder.user_id == current_user.userid
            )
        )
    )
    folder = result.scalar_one_or_none()
    if not folder:
        raise HTTPException(status_code=404, detail="Folder not found")

    bookmarks = []

    # Get judgment bookmarks in this folder
    result = await db.execute(
        select(UserBookmarkedJudgements, IndianJudgements)
        .join(IndianJudgements, UserBookmarkedJudgements.judgement_id == IndianJudgements.id)
        .where(
            and_(
                UserBookmarkedJudgements.user_id == current_user.userid,
                UserBookmarkedJudgements.folder_id == folder_id
            )
        )
        .order_by(UserBookmarkedJudgements.created_at.desc())
        .limit(limit)
        .offset(offset)
    )
    judgment_bookmarks = result.all()

    for bookmark, judgment in judgment_bookmarks:
        bookmarks.append({
            "id": bookmark.id,
            "type": "judgement",
            "item": {
                "id": judgment.id,
                "title": judgment.title,
                "judge": judgment.judge,
                "decision_date": judgment.decision_date.strftime("%Y-%m-%d") if judgment.decision_date else None,
                "court": judgment.court,
                "court_code": judgment.court_code,
                "pdf_url": judgment.pdf_link
            },
            "created_at": bookmark.created_at.isoformat() if bookmark.created_at else None
        })

    # Get central act bookmarks in this folder
    if len(bookmarks) < limit:
        remaining = limit - len(bookmarks)
        result = await db.execute(
            select(UserBookmarkedActs, CentralActs)
            .join(CentralActs, and_(
                UserBookmarkedActs.act_type == 'central',
                UserBookmarkedActs.act_id == CentralActs.id
            ))
            .where(
                and_(
                    UserBookmarkedActs.user_id == current_user.userid,
                    UserBookmarkedActs.folder_id == folder_id
                )
            )
            .order_by(UserBookmarkedActs.created_at.desc())
            .limit(remaining)
        )
        central_act_bookmarks = result.all()

        for bookmark, act in central_act_bookmarks:
            bookmarks.append({
                "id": bookmark.id,
                "type": "central_act",
                "item": {
                    "id": act.id,
                    "short_title": act.short_title,
                    "long_title": act.long_title,
                    "year": act.year,
                    "ministry": act.ministry
                },
                "created_at": bookmark.created_at.isoformat() if bookmark.created_at else None
            })

    # Get state act bookmarks in this folder
    if len(bookmarks) < limit:
        remaining = limit - len(bookmarks)
        result = await db.execute(
            select(UserBookmarkedActs, StateActs)
            .join(StateActs, and_(
                UserBookmarkedActs.act_type == 'state',
                UserBookmarkedActs.act_id == StateActs.id
            ))
            .where(
                and_(
                    UserBookmarkedActs.user_id == current_user.userid,
                    UserBookmarkedActs.folder_id == folder_id
                )
            )
            .order_by(UserBookmarkedActs.created_at.desc())
            .limit(remaining)
        )
        state_act_bookmarks = result.all()

        for bookmark, act in state_act_bookmarks:
            bookmarks.append({
                "id": bookmark.id,
                "type": "state_act",
                "item": {
                    "id": act.id,
                    "short_title": act.short_title,
                    "long_title": act.long_title,
                    "year": act.year,
                    "state": act.state
                },
                "created_at": bookmark.created_at.isoformat() if bookmark.created_at else None
            })

    # Get BNS-IPC mapping bookmarks
    if len(bookmarks) < limit:
        remaining = limit - len(bookmarks)
        result = await db.execute(
            select(UserBookmarkedMappings, BnsIpcEnhanced)
            .join(BnsIpcEnhanced, and_(
                UserBookmarkedMappings.mapping_type == 'bns_ipc',
                UserBookmarkedMappings.mapping_id == BnsIpcEnhanced.id
            ))
            .where(
                and_(
                    UserBookmarkedMappings.user_id == current_user.userid,
                    UserBookmarkedMappings.folder_id == folder_id
                )
            )
            .order_by(UserBookmarkedMappings.created_at.desc())
            .limit(remaining)
        )
        bns_bookmarks = result.all()

        for bookmark, mapping in bns_bookmarks:
            bookmarks.append({
                "id": bookmark.id,
                "type": "bns_ipc_mapping",
                "item": {
                    "id": mapping.id,
                    "bns_section": mapping.bns_section,
                    "ipc_section": mapping.ipc_section,
                    "subject": mapping.subject
                },
                "created_at": bookmark.created_at.isoformat() if bookmark.created_at else None
            })

    # Get BSA-IEA mapping bookmarks
    if len(bookmarks) < limit:
        remaining = limit - len(bookmarks)
        result = await db.execute(
            select(UserBookmarkedMappings, BsaIeaEnhanced)
            .join(BsaIeaEnhanced, and_(
                UserBookmarkedMappings.mapping_type == 'bsa_iea',
                UserBookmarkedMappings.mapping_id == BsaIeaEnhanced.id
            ))
            .where(
                and_(
                    UserBookmarkedMappings.user_id == current_user.userid,
                    UserBookmarkedMappings.folder_id == folder_id
                )
            )
            .order_by(UserBookmarkedMappings.created_at.desc())
            .limit(remaining)
        )
        bsa_bookmarks = result.all()

        for bookmark, mapping in bsa_bookmarks:
            bookmarks.append({
                "id": bookmark.id,
                "type": "bsa_iea_mapping",
                "item": {
                    "id": mapping.id,
                    "bsa_section": mapping.bsa_section,
                    "iea_section": mapping.iea_section,
                    "subject": mapping.subject
                },
                "created_at": bookmark.created_at.isoformat() if bookmark.created_at else None
            })

    # Get BNSS-CrPC mapping bookmarks
    if len(bookmarks) < limit:
        remaining = limit - len(bookmarks)
        result = await db.execute(
            select(UserBookmarkedMappings, BnssCrpcEnhanced)
            .join(BnssCrpcEnhanced, and_(
                UserBookmarkedMappings.mapping_type == 'bnss_crpc',
                UserBookmarkedMappings.mapping_id == BnssCrpcEnhanced.id
            ))
            .where(
                and_(
                    UserBookmarkedMappings.user_id == current_user.userid,
                    UserBookmarkedMappings.folder_id == folder_id
                )
            )
            .order_by(UserBookmarkedMappings.created_at.desc())
            .limit(remaining)
        )
        bnss_bookmarks = result.all()

        for bookmark, mapping in bnss_bookmarks:
            bookmarks.append({
                "id": bookmark.id,
                "type": "bnss_crpc_mapping",
                "item": {
                    "id": mapping.id,
                    "bnss_section": mapping.bnss_section,
                    "crpc_section": mapping.crpc_section,
                    "subject": mapping.subject
                },
                "created_at": bookmark.created_at.isoformat() if bookmark.created_at else None
            })

    # Sort all bookmarks by created_at desc
    bookmarks.sort(key=lambda x: x['created_at'] or '', reverse=True)
    bookmarks = bookmarks[:limit]

    return {
        "folder": {
            "id": folder.id,
            "name": folder.name,
            "created_at": folder.created_at.isoformat() if folder.created_at else None,
            "updated_at": folder.updated_at.isoformat() if folder.updated_at else None
        },
        "bookmarks": bookmarks,
        "pagination": {
            "limit": limit,
            "offset": offset,
            "has_more": len(bookmarks) == limit
        }
    }


# ===== Judgment Bookmarks =====


@router.post("/judgements/{judgement_id}")
async def bookmark_judgement(
    judgement_id: int,
    payload: dict = Body(None),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Bookmark a judgement."""
    try:
        # Check if judgement exists
        result = await db.execute(
            select(IndianJudgements).where(IndianJudgements.id == judgement_id)
        )
        judgement = result.scalar_one_or_none()
        if not judgement:
            raise HTTPException(status_code=404, detail="Judgement not found")

        # Check if already bookmarked
        existing = await db.execute(
            select(UserBookmarkedJudgements).where(
                and_(
                    UserBookmarkedJudgements.user_id == current_user.userid,
                    UserBookmarkedJudgements.judgement_id == judgement_id,
                )
            )
        )
        if existing.scalar_one_or_none():
            raise HTTPException(status_code=400, detail="Judgement already bookmarked")

        # Get folder_id from JSON body if provided
        folder_id = payload.get("folder_id") if payload else None
        
        # Validate folder_id if provided
        if folder_id is not None:
            folder_result = await db.execute(
                select(BookmarkFolder).where(
                    and_(
                        BookmarkFolder.id == folder_id,
                        BookmarkFolder.user_id == current_user.userid
                    )
                )
            )
            if not folder_result.scalar_one_or_none():
                raise HTTPException(status_code=404, detail="Folder not found or does not belong to user")

        bookmark = UserBookmarkedJudgements(
            user_id=current_user.userid,
            judgement_id=judgement_id,
            folder_id=folder_id,
        )
        db.add(bookmark)
        await db.commit()
        await db.refresh(bookmark)

        return {
            "id": bookmark.id,
            "judgement_id": bookmark.judgement_id,
            "folder_id": bookmark.folder_id,
            "created_at": bookmark.created_at.isoformat() if bookmark.created_at else None,
        }

    except HTTPException:
        raise
    except Exception as e:
        await db.rollback()
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/judgements/{judgement_id}")
async def remove_judgement_bookmark(
    judgement_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Remove a judgement bookmark."""
    result = await db.execute(
        select(UserBookmarkedJudgements).where(
            UserBookmarkedJudgements.user_id == current_user.userid,
            UserBookmarkedJudgements.judgement_id == judgement_id,
        )
    )
    bookmark = result.scalar_one_or_none()

    if not bookmark:
        raise HTTPException(status_code=404, detail="Bookmark not found")

    await db.delete(bookmark)
    await db.commit()

    return {"message": "Bookmark removed successfully"}


# ===== Act Bookmarks =====


@router.post("/acts/{act_type}/{act_id}")
async def bookmark_act(
    act_type: str,
    act_id: int,
    payload: dict = Body(None),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Bookmark an act (central or state)."""
    try:
        if act_type not in ["central", "state"]:
            raise HTTPException(status_code=400, detail="Invalid act_type. Must be 'central' or 'state'")

        # Check if act exists
        if act_type == "central":
            result = await db.execute(select(CentralActs).where(CentralActs.id == act_id))
        else:
            result = await db.execute(select(StateActs).where(StateActs.id == act_id))

        act = result.scalar_one_or_none()
        if not act:
            raise HTTPException(status_code=404, detail="Act not found")

        # Check if already bookmarked
        existing = await db.execute(
            select(UserBookmarkedActs).where(
                and_(
                    UserBookmarkedActs.user_id == current_user.userid,
                    UserBookmarkedActs.act_type == act_type,
                    UserBookmarkedActs.act_id == act_id,
                )
            )
        )
        if existing.scalar_one_or_none():
            raise HTTPException(status_code=400, detail="Act already bookmarked")

        # Get folder_id from JSON body if provided
        folder_id = payload.get("folder_id") if payload else None
        
        # Validate folder_id if provided
        if folder_id is not None:
            folder_result = await db.execute(
                select(BookmarkFolder).where(
                    and_(
                        BookmarkFolder.id == folder_id,
                        BookmarkFolder.user_id == current_user.userid
                    )
                )
            )
            if not folder_result.scalar_one_or_none():
                raise HTTPException(status_code=404, detail="Folder not found or does not belong to user")

        bookmark = UserBookmarkedActs(
            user_id=current_user.userid,
            act_type=act_type,
            act_id=act_id,
            folder_id=folder_id,
        )
        db.add(bookmark)
        await db.commit()
        await db.refresh(bookmark)

        return {
            "id": bookmark.id,
            "act_type": bookmark.act_type,
            "act_id": bookmark.act_id,
            "folder_id": bookmark.folder_id,
            "created_at": bookmark.created_at.isoformat() if bookmark.created_at else None,
        }

    except HTTPException:
        raise
    except Exception as e:
        await db.rollback()
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/acts/{act_type}/{act_id}")
async def remove_act_bookmark(
    act_type: str,
    act_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Remove an act bookmark."""
    result = await db.execute(
        select(UserBookmarkedActs).where(
            UserBookmarkedActs.user_id == current_user.userid,
            UserBookmarkedActs.act_type == act_type,
            UserBookmarkedActs.act_id == act_id,
        )
    )
    bookmark = result.scalar_one_or_none()

    if not bookmark:
        raise HTTPException(status_code=404, detail="Bookmark not found")

    await db.delete(bookmark)
    await db.commit()

    return {"message": "Bookmark removed successfully"}


# ===== Mapping Bookmarks =====

VALID_MAPPING_TYPES = ['bns_ipc', 'bsa_iea', 'bnss_crpc']


@router.post("/mappings/{mapping_type}/{mapping_id}")
async def bookmark_mapping(
    mapping_type: str,
    mapping_id: int,
    payload: dict = Body(None),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Bookmark a law mapping (bns_ipc, bsa_iea, or bnss_crpc)."""
    try:
        if mapping_type not in VALID_MAPPING_TYPES:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid mapping_type. Must be one of: {', '.join(VALID_MAPPING_TYPES)}"
            )

        # Check if mapping exists
        if mapping_type == 'bns_ipc':
            result = await db.execute(select(BnsIpcEnhanced).where(BnsIpcEnhanced.id == mapping_id))
        elif mapping_type == 'bsa_iea':
            result = await db.execute(select(BsaIeaEnhanced).where(BsaIeaEnhanced.id == mapping_id))
        elif mapping_type == 'bnss_crpc':
            result = await db.execute(select(BnssCrpcEnhanced).where(BnssCrpcEnhanced.id == mapping_id))

        mapping = result.scalar_one_or_none()
        if not mapping:
            raise HTTPException(status_code=404, detail=f"{mapping_type} mapping with id {mapping_id} not found")

        # Get folder_id from JSON body if provided
        folder_id = payload.get("folder_id") if payload else None

        # Validate folder_id if provided
        if folder_id is not None:
            folder_result = await db.execute(
                select(BookmarkFolder).where(
                    and_(
                        BookmarkFolder.id == folder_id,
                        BookmarkFolder.user_id == current_user.userid
                    )
                )
            )
            if not folder_result.scalar_one_or_none():
                raise HTTPException(status_code=404, detail="Folder not found or does not belong to user")

        # Check if already bookmarked
        existing = await db.execute(
            select(UserBookmarkedMappings).where(
                and_(
                    UserBookmarkedMappings.user_id == current_user.userid,
                    UserBookmarkedMappings.mapping_type == mapping_type,
                    UserBookmarkedMappings.mapping_id == mapping_id
                )
            )
        )
        if existing.scalar_one_or_none():
            raise HTTPException(status_code=400, detail="Mapping already bookmarked")

        # Create bookmark
        bookmark = UserBookmarkedMappings(
            user_id=current_user.userid,
            mapping_type=mapping_type,
            mapping_id=mapping_id,
            folder_id=folder_id
        )
        db.add(bookmark)
        await db.commit()
        await db.refresh(bookmark)

        return {
            "id": bookmark.id,
            "mapping_type": bookmark.mapping_type,
            "mapping_id": bookmark.mapping_id,
            "folder_id": bookmark.folder_id,
            "created_at": bookmark.created_at.isoformat() if bookmark.created_at else None,
            "message": "Mapping bookmarked successfully"
        }

    except HTTPException:
        raise
    except Exception as e:
        await db.rollback()
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/mappings/{mapping_type}/{mapping_id}")
async def remove_mapping_bookmark(
    mapping_type: str,
    mapping_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Remove a mapping bookmark."""
    if mapping_type not in VALID_MAPPING_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid mapping_type. Must be one of: {', '.join(VALID_MAPPING_TYPES)}"
        )

    result = await db.execute(
        select(UserBookmarkedMappings).where(
            and_(
                UserBookmarkedMappings.user_id == current_user.userid,
                UserBookmarkedMappings.mapping_type == mapping_type,
                UserBookmarkedMappings.mapping_id == mapping_id
            )
        )
    )
    bookmark = result.scalar_one_or_none()

    if not bookmark:
        raise HTTPException(status_code=404, detail="Bookmark not found")

    await db.delete(bookmark)
    await db.commit()

    return {"message": "Mapping bookmark removed successfully"}


# Valid bookmark types for filtering
VALID_BOOKMARK_TYPES = [
    "judgement", "central_act", "state_act",
    "bsa_iea_mapping", "bns_ipc_mapping", "bnss_crpc_mapping"
]


def clean_judgment_title(title: str) -> str:
    """Clean judgment title by splitting on ' of ' to get party names."""
    if title and " of " in title:
        return title.split(" of ", 1)[1].strip()
    return title


# ===== Get All User Bookmarks =====


@router.get("")
async def get_user_bookmarks(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    limit: int = Query(50, ge=1, le=1000),
    offset: int = Query(0, ge=0),
    folder_id: Optional[int] = Query(None, description="Filter by folder ID (0 for bookmarks without folder)"),
    type: Optional[str] = Query(None, description="Filter by bookmark type: 'judgement', 'central_act', 'state_act', 'bsa_iea_mapping', 'bns_ipc_mapping', 'bnss_crpc_mapping'"),
):
    """
    Get user's bookmarks as a unified, paginated list sorted by created_at desc.

    - **limit**: Number of bookmarks to return (default 50, max 1000)
    - **offset**: Offset for pagination
    - **folder_id**: Filter by folder ID. Use 0 for bookmarks without folder (unfiled)
    - **type**: Filter by bookmark type

    Returns bookmarks in true chronological order (most recent first) across all types.
    """
    try:
        # Validate type if provided
        if type and type not in VALID_BOOKMARK_TYPES:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid type. Must be one of: {', '.join(VALID_BOOKMARK_TYPES)}"
            )

        bookmarks = []

        # Build base filter conditions
        judgement_filter = UserBookmarkedJudgements.user_id == current_user.userid
        act_filter = UserBookmarkedActs.user_id == current_user.userid
        mapping_filter = UserBookmarkedMappings.user_id == current_user.userid

        # Determine which bookmark types to fetch based on type filter
        fetch_judgements = type is None or type == "judgement"
        fetch_central_acts = type is None or type == "central_act"
        fetch_state_acts = type is None or type == "state_act"
        fetch_bsa_mappings = type is None or type == "bsa_iea_mapping"
        fetch_bns_mappings = type is None or type == "bns_ipc_mapping"
        fetch_bnss_mappings = type is None or type == "bnss_crpc_mapping"

        # Handle folder_id filtering
        if folder_id is not None:
            if folder_id == 0:
                # Special case: folder_id=0 means bookmarks without folder
                judgement_filter = and_(judgement_filter, UserBookmarkedJudgements.folder_id.is_(None))
                act_filter = and_(act_filter, UserBookmarkedActs.folder_id.is_(None))
                mapping_filter = and_(mapping_filter, UserBookmarkedMappings.folder_id.is_(None))
            else:
                # Verify folder belongs to user
                folder_result = await db.execute(
                    select(BookmarkFolder).where(
                        and_(
                            BookmarkFolder.id == folder_id,
                            BookmarkFolder.user_id == current_user.userid
                        )
                    )
                )
                if not folder_result.scalar_one_or_none():
                    raise HTTPException(status_code=404, detail="Folder not found or does not belong to user")

                judgement_filter = and_(judgement_filter, UserBookmarkedJudgements.folder_id == folder_id)
                act_filter = and_(act_filter, UserBookmarkedActs.folder_id == folder_id)
                mapping_filter = and_(mapping_filter, UserBookmarkedMappings.folder_id == folder_id)

        # When type is specified, apply offset to that type's query
        # When mixing types, fetch more to account for sorting across types
        query_offset = offset if type is not None else 0
        query_limit = limit if type is not None else (limit + offset) * 2

        # Get judgement bookmarks
        if fetch_judgements:
            result = await db.execute(
                select(UserBookmarkedJudgements, IndianJudgements, BookmarkFolder)
                .join(IndianJudgements, UserBookmarkedJudgements.judgement_id == IndianJudgements.id)
                .outerjoin(BookmarkFolder, UserBookmarkedJudgements.folder_id == BookmarkFolder.id)
                .where(judgement_filter)
                .order_by(UserBookmarkedJudgements.created_at.desc())
                .limit(query_limit)
                .offset(query_offset if type == "judgement" else 0)
            )
            judgement_bookmarks = result.all()

            for bookmark, judgement, folder in judgement_bookmarks:
                bookmark_data = {
                    "id": bookmark.id,
                    "type": "judgement",
                    "item": {
                        "id": judgement.id,
                        "title": clean_judgment_title(judgement.title),
                        "judge": judgement.judge,
                        "decision_date": judgement.decision_date.strftime("%Y-%m-%d") if judgement.decision_date else None,
                        "court": judgement.court,
                        "court_code": judgement.court_code,
                        "pdf_url": judgement.pdf_link
                    },
                    "created_at": bookmark.created_at.isoformat() if bookmark.created_at else None
                }
                if folder:
                    bookmark_data["folder"] = {"id": folder.id, "name": folder.name}
                bookmarks.append(bookmark_data)

        # Get central act bookmarks
        if fetch_central_acts:
            result = await db.execute(
                select(UserBookmarkedActs, CentralActs, BookmarkFolder)
                .join(CentralActs, and_(
                    UserBookmarkedActs.act_type == 'central',
                    UserBookmarkedActs.act_id == CentralActs.id
                ))
                .outerjoin(BookmarkFolder, UserBookmarkedActs.folder_id == BookmarkFolder.id)
                .where(act_filter)
                .order_by(UserBookmarkedActs.created_at.desc())
                .limit(query_limit)
                .offset(query_offset if type == "central_act" else 0)
            )
            central_act_bookmarks = result.all()

            for bookmark, act, folder in central_act_bookmarks:
                bookmark_data = {
                    "id": bookmark.id,
                    "type": "central_act",
                    "item": {
                        "id": act.id,
                        "short_title": act.short_title,
                        "long_title": act.long_title,
                        "year": act.year,
                        "ministry": act.ministry
                    },
                    "created_at": bookmark.created_at.isoformat() if bookmark.created_at else None
                }
                if folder:
                    bookmark_data["folder"] = {"id": folder.id, "name": folder.name}
                bookmarks.append(bookmark_data)

        # Get state act bookmarks
        if fetch_state_acts:
            result = await db.execute(
                select(UserBookmarkedActs, StateActs, BookmarkFolder)
                .join(StateActs, and_(
                    UserBookmarkedActs.act_type == 'state',
                    UserBookmarkedActs.act_id == StateActs.id
                ))
                .outerjoin(BookmarkFolder, UserBookmarkedActs.folder_id == BookmarkFolder.id)
                .where(act_filter)
                .order_by(UserBookmarkedActs.created_at.desc())
                .limit(query_limit)
                .offset(query_offset if type == "state_act" else 0)
            )
            state_act_bookmarks = result.all()

            for bookmark, act, folder in state_act_bookmarks:
                bookmark_data = {
                    "id": bookmark.id,
                    "type": "state_act",
                    "item": {
                        "id": act.id,
                        "short_title": act.short_title,
                        "long_title": act.long_title,
                        "year": act.year,
                        "state": act.state
                    },
                    "created_at": bookmark.created_at.isoformat() if bookmark.created_at else None
                }
                if folder:
                    bookmark_data["folder"] = {"id": folder.id, "name": folder.name}
                bookmarks.append(bookmark_data)

        # Get BSA-IEA mapping bookmarks
        if fetch_bsa_mappings:
            result = await db.execute(
                select(UserBookmarkedMappings, BsaIeaEnhanced, BookmarkFolder)
                .join(BsaIeaEnhanced, and_(
                    UserBookmarkedMappings.mapping_type == 'bsa_iea',
                    UserBookmarkedMappings.mapping_id == BsaIeaEnhanced.id
                ))
                .outerjoin(BookmarkFolder, UserBookmarkedMappings.folder_id == BookmarkFolder.id)
                .where(mapping_filter)
                .order_by(UserBookmarkedMappings.created_at.desc())
                .limit(query_limit)
                .offset(query_offset if type == "bsa_iea_mapping" else 0)
            )
            bsa_bookmarks = result.all()

            for bookmark, mapping, folder in bsa_bookmarks:
                bookmark_data = {
                    "id": bookmark.id,
                    "type": "bsa_iea_mapping",
                    "item": {
                        "id": mapping.id,
                        "bsa_section": mapping.bsa_section,
                        "iea_section": mapping.iea_section,
                        "subject": mapping.subject
                    },
                    "created_at": bookmark.created_at.isoformat() if bookmark.created_at else None
                }
                if folder:
                    bookmark_data["folder"] = {"id": folder.id, "name": folder.name}
                bookmarks.append(bookmark_data)

        # Get BNS-IPC mapping bookmarks
        if fetch_bns_mappings:
            result = await db.execute(
                select(UserBookmarkedMappings, BnsIpcEnhanced, BookmarkFolder)
                .join(BnsIpcEnhanced, and_(
                    UserBookmarkedMappings.mapping_type == 'bns_ipc',
                    UserBookmarkedMappings.mapping_id == BnsIpcEnhanced.id
                ))
                .outerjoin(BookmarkFolder, UserBookmarkedMappings.folder_id == BookmarkFolder.id)
                .where(mapping_filter)
                .order_by(UserBookmarkedMappings.created_at.desc())
                .limit(query_limit)
                .offset(query_offset if type == "bns_ipc_mapping" else 0)
            )
            bns_bookmarks = result.all()

            for bookmark, mapping, folder in bns_bookmarks:
                bookmark_data = {
                    "id": bookmark.id,
                    "type": "bns_ipc_mapping",
                    "item": {
                        "id": mapping.id,
                        "bns_section": mapping.bns_section,
                        "ipc_section": mapping.ipc_section,
                        "subject": mapping.subject
                    },
                    "created_at": bookmark.created_at.isoformat() if bookmark.created_at else None
                }
                if folder:
                    bookmark_data["folder"] = {"id": folder.id, "name": folder.name}
                bookmarks.append(bookmark_data)

        # Get BNSS-CrPC mapping bookmarks
        if fetch_bnss_mappings:
            result = await db.execute(
                select(UserBookmarkedMappings, BnssCrpcEnhanced, BookmarkFolder)
                .join(BnssCrpcEnhanced, and_(
                    UserBookmarkedMappings.mapping_type == 'bnss_crpc',
                    UserBookmarkedMappings.mapping_id == BnssCrpcEnhanced.id
                ))
                .outerjoin(BookmarkFolder, UserBookmarkedMappings.folder_id == BookmarkFolder.id)
                .where(mapping_filter)
                .order_by(UserBookmarkedMappings.created_at.desc())
                .limit(query_limit)
                .offset(query_offset if type == "bnss_crpc_mapping" else 0)
            )
            bnss_bookmarks = result.all()

            for bookmark, mapping, folder in bnss_bookmarks:
                bookmark_data = {
                    "id": bookmark.id,
                    "type": "bnss_crpc_mapping",
                    "item": {
                        "id": mapping.id,
                        "bnss_section": mapping.bnss_section,
                        "crpc_section": mapping.crpc_section,
                        "subject": mapping.subject
                    },
                    "created_at": bookmark.created_at.isoformat() if bookmark.created_at else None
                }
                if folder:
                    bookmark_data["folder"] = {"id": folder.id, "name": folder.name}
                bookmarks.append(bookmark_data)

        # Sort all bookmarks by created_at desc (for unified view)
        if type is None:
            bookmarks.sort(key=lambda x: x['created_at'] or '', reverse=True)
            # Apply offset and limit after sorting
            bookmarks = bookmarks[offset:offset + limit]

        return {
            "bookmarks": bookmarks,
            "pagination": {
                "limit": limit,
                "offset": offset,
                "current_page_size": len(bookmarks),
                "has_more": len(bookmarks) == limit
            }
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
