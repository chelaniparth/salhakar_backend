"""Notes routes - user notes management."""

from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import select, func, or_
from sqlalchemy.ext.asyncio import AsyncSession

from ..core.database import get_db
from ..core.security import get_current_user
from ..models import Folder, Note, User


# Valid reference types for notes
VALID_REFERENCE_TYPES = ["judgement", "central_act", "state_act", "bns_ipc", "bsa_iea", "bnss_crpc"]


def clean_judgment_title(title: str) -> str:
    """Clean judgment title by splitting on ' of ' to get party names."""
    if title and " of " in title:
        return title.split(" of ", 1)[1].strip()
    return title

router = APIRouter(prefix="/api/notes", tags=["Notes"])


class NoteCreate(BaseModel):
    """Request model for creating a note."""

    title: str = Field(..., min_length=1, max_length=200)
    content: Optional[str] = None
    reference_type: str = Field(..., description="Type of reference: judgment, act, mapping")
    reference_id: int
    reference_data: Optional[dict] = None
    folder_id: Optional[int] = None
    tags: Optional[List[str]] = None


class NoteUpdate(BaseModel):
    """Request model for updating a note."""

    title: Optional[str] = Field(None, min_length=1, max_length=200)
    content: Optional[str] = None
    folder_id: Optional[int] = None
    tags: Optional[List[str]] = None


class FolderCreate(BaseModel):
    """Request model for creating a folder."""

    name: str = Field(..., min_length=1, max_length=100)


# ===== Note Folders =====


@router.get("/folders")
async def list_folders(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Get all note folders for the current user."""
    result = await db.execute(
        select(Folder)
        .where(Folder.user_id == current_user.userid)
        .order_by(Folder.name.asc())
    )
    folders = result.scalars().all()

    return {
        "total": len(folders),
        "folders": [
            {
                "id": f.id,
                "name": f.name,
                "created_at": f.created_at.isoformat() if f.created_at else None,
                "updated_at": f.updated_at.isoformat() if f.updated_at else None,
            }
            for f in folders
        ],
    }


@router.post("/folders")
async def create_folder(
    folder: FolderCreate,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Create a new note folder."""
    # Check if folder with same name exists
    result = await db.execute(
        select(Folder).where(
            Folder.user_id == current_user.userid,
            Folder.name == folder.name,
        )
    )
    existing = result.scalar_one_or_none()
    if existing:
        raise HTTPException(status_code=400, detail="Folder with this name already exists")

    new_folder = Folder(user_id=current_user.userid, name=folder.name)
    db.add(new_folder)
    await db.commit()
    await db.refresh(new_folder)

    return {
        "id": new_folder.id,
        "name": new_folder.name,
        "created_at": new_folder.created_at.isoformat() if new_folder.created_at else None,
    }


@router.put("/folders/{folder_id}")
async def update_folder(
    folder_id: int,
    folder: FolderCreate,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Update a note folder."""
    result = await db.execute(
        select(Folder).where(
            Folder.id == folder_id,
            Folder.user_id == current_user.userid,
        )
    )
    existing_folder = result.scalar_one_or_none()
    if not existing_folder:
        raise HTTPException(status_code=404, detail="Folder not found")

    existing_folder.name = folder.name
    await db.commit()
    await db.refresh(existing_folder)

    return {
        "id": existing_folder.id,
        "name": existing_folder.name,
        "updated_at": existing_folder.updated_at.isoformat() if existing_folder.updated_at else None,
    }


@router.delete("/folders/{folder_id}")
async def delete_folder(
    folder_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Delete a note folder."""
    result = await db.execute(
        select(Folder).where(
            Folder.id == folder_id,
            Folder.user_id == current_user.userid,
        )
    )
    folder = result.scalar_one_or_none()
    if not folder:
        raise HTTPException(status_code=404, detail="Folder not found")

    await db.delete(folder)
    await db.commit()

    return {"message": "Folder deleted successfully"}


# ===== Notes =====


@router.get("")
async def get_user_notes(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    folder_id: Optional[int] = Query(None, description="Filter by folder ID"),
    reference_type: Optional[str] = Query(None, description="Filter by reference type"),
    search: Optional[str] = Query(None, description="Search in title and content"),
    tags: Optional[str] = Query(None, description="Comma-separated list of tags to filter by"),
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
):
    """
    Get all notes for the current user with filtering and pagination.

    - **folder_id**: Filter by folder
    - **reference_type**: Filter by reference type (judgement, central_act, state_act, bns_ipc, bsa_iea, bnss_crpc)
    - **search**: Search in title and content
    - **tags**: Comma-separated list of tags to filter by
    """
    # Build base query
    base_filter = Note.user_id == current_user.userid
    query = select(Note).where(base_filter)
    count_query = select(func.count(Note.id)).where(base_filter)

    # Apply folder filter
    if folder_id is not None:
        query = query.where(Note.folder_id == folder_id)
        count_query = count_query.where(Note.folder_id == folder_id)

    # Apply reference_type filter with validation
    if reference_type:
        if reference_type not in VALID_REFERENCE_TYPES:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid reference_type. Must be one of: {', '.join(VALID_REFERENCE_TYPES)}"
            )
        query = query.where(Note.reference_type == reference_type)
        count_query = count_query.where(Note.reference_type == reference_type)

    # Apply search filter
    if search:
        search_pattern = f"%{search}%"
        search_filter = or_(
            Note.title.ilike(search_pattern),
            Note.content.ilike(search_pattern)
        )
        query = query.where(search_filter)
        count_query = count_query.where(search_filter)

    # Apply tags filter
    if tags:
        tag_list = [t.strip() for t in tags.split(",") if t.strip()]
        if tag_list:
            query = query.where(Note.tags.contains(tag_list))
            count_query = count_query.where(Note.tags.contains(tag_list))

    # Get total count for pagination
    count_result = await db.execute(count_query)
    total_count = count_result.scalar() or 0

    # Apply ordering and pagination
    query = query.order_by(Note.updated_at.desc().nullslast())
    query = query.offset(offset).limit(limit)

    result = await db.execute(query)
    notes = result.scalars().all()

    return {
        "success": True,
        "data": {
            "notes": [
                {
                    "id": n.id,
                    "title": clean_judgment_title(n.title) if n.reference_type == "judgement" else n.title,
                    "content": n.content,
                    "reference_type": n.reference_type,
                    "reference_id": n.reference_id,
                    "reference_data": n.reference_data,
                    "folder_id": n.folder_id,
                    "tags": n.tags,
                    "created_at": n.created_at.isoformat() if n.created_at else None,
                    "updated_at": n.updated_at.isoformat() if n.updated_at else None,
                }
                for n in notes
            ],
            "pagination": {
                "total_count": total_count,
                "limit": limit,
                "offset": offset,
                "has_more": (offset + limit) < total_count
            }
        }
    }


@router.get("/reference/{reference_type}/{reference_id}")
async def get_notes_by_reference(
    reference_type: str,
    reference_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Get notes for a specific reference (judgment, act, etc.)."""
    result = await db.execute(
        select(Note).where(
            Note.user_id == current_user.userid,
            Note.reference_type == reference_type,
            Note.reference_id == reference_id,
        )
    )
    notes = result.scalars().all()

    return {
        "total": len(notes),
        "notes": [
            {
                "id": n.id,
                "title": n.title,
                "content": n.content,
                "tags": n.tags,
                "created_at": n.created_at.isoformat() if n.created_at else None,
                "updated_at": n.updated_at.isoformat() if n.updated_at else None,
            }
            for n in notes
        ],
    }


@router.post("")
async def create_note(
    note: NoteCreate,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Create a new note."""
    new_note = Note(
        user_id=current_user.userid,
        title=note.title,
        content=note.content,
        reference_type=note.reference_type,
        reference_id=note.reference_id,
        reference_data=note.reference_data,
        folder_id=note.folder_id,
        tags=note.tags,
    )
    db.add(new_note)
    await db.commit()
    await db.refresh(new_note)

    return {
        "id": new_note.id,
        "title": new_note.title,
        "content": new_note.content,
        "reference_type": new_note.reference_type,
        "reference_id": new_note.reference_id,
        "folder_id": new_note.folder_id,
        "tags": new_note.tags,
        "created_at": new_note.created_at.isoformat() if new_note.created_at else None,
    }


@router.put("/{note_id}")
async def update_note(
    note_id: int,
    note_update: NoteUpdate,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Update a note."""
    result = await db.execute(
        select(Note).where(
            Note.id == note_id,
            Note.user_id == current_user.userid,
        )
    )
    note = result.scalar_one_or_none()
    if not note:
        raise HTTPException(status_code=404, detail="Note not found")

    if note_update.title is not None:
        note.title = note_update.title
    if note_update.content is not None:
        note.content = note_update.content
    if note_update.folder_id is not None:
        note.folder_id = note_update.folder_id
    if note_update.tags is not None:
        note.tags = note_update.tags

    await db.commit()
    await db.refresh(note)

    return {
        "id": note.id,
        "title": note.title,
        "content": note.content,
        "folder_id": note.folder_id,
        "tags": note.tags,
        "updated_at": note.updated_at.isoformat() if note.updated_at else None,
    }


@router.delete("/{note_id}")
async def delete_note(
    note_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Delete a note."""
    result = await db.execute(
        select(Note).where(
            Note.id == note_id,
            Note.user_id == current_user.userid,
        )
    )
    note = result.scalar_one_or_none()
    if not note:
        raise HTTPException(status_code=404, detail="Note not found")

    await db.delete(note)
    await db.commit()

    return {"message": "Note deleted successfully"}
