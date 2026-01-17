"""Calendar routes - event management."""

from datetime import date, time, datetime
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import select, and_
from sqlalchemy.ext.asyncio import AsyncSession

from ..core.database import get_db
from ..core.security import get_current_user
from ..models import Calendar, User

router = APIRouter(prefix="/api/calendar", tags=["Calendar"])


class CalendarEventCreate(BaseModel):
    """Request model for creating a calendar event."""

    event_title: str = Field(..., min_length=1, max_length=255)
    description: Optional[str] = Field(None, max_length=2000)
    date: date
    time: time


class CalendarEventUpdate(BaseModel):
    """Request model for updating a calendar event."""

    event_title: Optional[str] = Field(None, min_length=1, max_length=255)
    description: Optional[str] = Field(None, max_length=2000)
    date: Optional[date] = None
    time: Optional[time] = None


@router.post("/events")
async def create_calendar_event(
    event: CalendarEventCreate,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Create a new calendar event."""
    new_event = Calendar(
        event_title=event.event_title,
        description=event.description,
        date=event.date,
        time=event.time,
    )
    db.add(new_event)
    await db.commit()
    await db.refresh(new_event)

    return {
        "id": new_event.id,
        "event_title": new_event.event_title,
        "description": new_event.description,
        "date": new_event.date.isoformat() if new_event.date else None,
        "time": new_event.time.isoformat() if new_event.time else None,
        "created_at": new_event.created_at.isoformat() if new_event.created_at else None,
    }


@router.get("/events")
async def get_calendar_events(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    date_from: Optional[date] = None,
    date_to: Optional[date] = None,
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
):
    """Get calendar events with optional date range filter."""
    query = select(Calendar)

    if date_from:
        query = query.where(Calendar.date >= date_from)
    if date_to:
        query = query.where(Calendar.date <= date_to)

    query = query.order_by(Calendar.date.asc(), Calendar.time.asc())
    query = query.offset(offset).limit(limit)

    result = await db.execute(query)
    events = result.scalars().all()

    return {
        "total": len(events),
        "events": [
            {
                "id": e.id,
                "event_title": e.event_title,
                "description": e.description,
                "date": e.date.isoformat() if e.date else None,
                "time": e.time.isoformat() if e.time else None,
                "created_at": e.created_at.isoformat() if e.created_at else None,
                "updated_at": e.updated_at.isoformat() if e.updated_at else None,
            }
            for e in events
        ],
    }


@router.get("/events/{event_id}")
async def get_calendar_event(
    event_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Get a specific calendar event by ID."""
    result = await db.execute(select(Calendar).where(Calendar.id == event_id))
    event = result.scalar_one_or_none()

    if not event:
        raise HTTPException(status_code=404, detail="Event not found")

    return {
        "id": event.id,
        "event_title": event.event_title,
        "description": event.description,
        "date": event.date.isoformat() if event.date else None,
        "time": event.time.isoformat() if event.time else None,
        "created_at": event.created_at.isoformat() if event.created_at else None,
        "updated_at": event.updated_at.isoformat() if event.updated_at else None,
    }


@router.put("/events/{event_id}")
async def update_calendar_event(
    event_id: int,
    event_update: CalendarEventUpdate,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Update a calendar event."""
    result = await db.execute(select(Calendar).where(Calendar.id == event_id))
    event = result.scalar_one_or_none()

    if not event:
        raise HTTPException(status_code=404, detail="Event not found")

    # Update fields if provided
    if event_update.event_title is not None:
        event.event_title = event_update.event_title
    if event_update.description is not None:
        event.description = event_update.description
    if event_update.date is not None:
        event.date = event_update.date
    if event_update.time is not None:
        event.time = event_update.time

    await db.commit()
    await db.refresh(event)

    return {
        "id": event.id,
        "event_title": event.event_title,
        "description": event.description,
        "date": event.date.isoformat() if event.date else None,
        "time": event.time.isoformat() if event.time else None,
        "updated_at": event.updated_at.isoformat() if event.updated_at else None,
    }


@router.delete("/events/{event_id}")
async def delete_calendar_event(
    event_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Delete a calendar event."""
    result = await db.execute(select(Calendar).where(Calendar.id == event_id))
    event = result.scalar_one_or_none()

    if not event:
        raise HTTPException(status_code=404, detail="Event not found")

    await db.delete(event)
    await db.commit()

    return {"message": "Event deleted successfully"}
