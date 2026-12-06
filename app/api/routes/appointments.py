from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import and_, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import current_user
from app.api.schemas import AppointmentCreate, AppointmentPublic, AppointmentUpdate, AvailabilityUpdate
from app.core.config import get_settings
from app.db.models import Appointment, DoctorAvailability, DoctorPatientRelationship, DoctorProfile, User
from app.db.session import get_session

router = APIRouter(prefix="/appointments", tags=["appointments"])
ACTIVE_STATES = ("REQUESTED", "BOOKED", "CHECKED_IN")


@router.post("", response_model=AppointmentPublic, status_code=201)
async def book_appointment(body: AppointmentCreate, user: User = Depends(current_user),
                           session: AsyncSession = Depends(get_session)):
    if user.role != "PATIENT":
        raise HTTPException(403, "Only patients can request appointments")
    if body.starts_at.tzinfo is None:
        raise HTTPException(400, "starts_at must include a timezone")
    starts_at = body.starts_at.astimezone(timezone.utc)
    ends_at = starts_at + timedelta(minutes=30)
    if starts_at.minute % 30 or starts_at.second or starts_at.microsecond:
        raise HTTPException(400, "Appointment starts must align to a 30-minute slot")
    if starts_at <= datetime.now(timezone.utc) or starts_at > datetime.now(timezone.utc) + timedelta(days=180):
        raise HTTPException(400, "Appointment must be within the next 180 days")
    lock_ids = sorted([user.id, body.doctor_id], key=str)
    locked = (await session.scalars(select(User).where(User.id.in_(lock_ids)).order_by(User.id).with_for_update())).all()
    doctor = next((candidate for candidate in locked if candidate.id == body.doctor_id), None)
    profile = await session.get(DoctorProfile, body.doctor_id)
    if not doctor or doctor.role != "STAFF" or doctor.staff_category != "DOCTOR" or not doctor.active or not profile or profile.verification_status != "VERIFIED":
        raise HTTPException(404, "Doctor not found")
    clinic_zone = ZoneInfo(get_settings().clinic_timezone)
    local_start = starts_at.astimezone(clinic_zone)
    local_end = ends_at.astimezone(clinic_zone)
    if local_start.date() != local_end.date():
        raise HTTPException(400, "Appointments cannot cross the clinic's local midnight")
    weekday_schedule = (await session.scalars(select(DoctorAvailability).where(
        DoctorAvailability.doctor_id == doctor.id, DoctorAvailability.weekday == local_start.weekday()))).all()
    if not any(item.starts_at <= local_start.time().replace(tzinfo=None) and
               item.ends_at >= local_end.time().replace(tzinfo=None) for item in weekday_schedule):
        raise HTTPException(409, "The requested time is outside the doctor's published availability")
    conflict = await session.scalar(select(Appointment.id).where(
        Appointment.status.in_(ACTIVE_STATES), Appointment.starts_at < ends_at, Appointment.ends_at > starts_at,
        or_(Appointment.doctor_id == doctor.id, Appointment.patient_id == user.id)).limit(1))
    if conflict:
        raise HTTPException(409, "The doctor or patient already has an appointment during that time")
    appointment = Appointment(doctor_id=doctor.id, patient_id=user.id, starts_at=starts_at,
                              ends_at=ends_at, reason=body.reason, status="REQUESTED")
    session.add(appointment)
    await session.commit()
    await session.refresh(appointment)
    return appointment


@router.get("", response_model=list[AppointmentPublic])
async def list_appointments(user: User = Depends(current_user), session: AsyncSession = Depends(get_session)):
    if user.role == "PATIENT":
        stmt = select(Appointment).where(Appointment.patient_id == user.id)
    elif user.role == "STAFF" and user.staff_category == "DOCTOR":
        stmt = select(Appointment).where(Appointment.doctor_id == user.id)
    elif user.role == "ADMIN":
        stmt = select(Appointment)
    elif user.role == "STAFF":
        stmt = select(Appointment).where(Appointment.staff_id == user.id)
    else:
        raise HTTPException(403, "Appointment access denied")
    return list((await session.scalars(stmt.order_by(Appointment.starts_at).limit(500))).all())


@router.get("/doctors")
async def list_doctors(user: User = Depends(current_user), session: AsyncSession = Depends(get_session)):
    rows = (await session.scalars(select(User).join(DoctorProfile, DoctorProfile.user_id == User.id).where(
        User.role == "STAFF", User.staff_category == "DOCTOR", User.active.is_(True), DoctorProfile.verification_status == "VERIFIED")
        .order_by(User.full_name))).all()
    return {"success": True, "data": [{"id": str(d.id), "name": d.full_name} for d in rows], "metadata": {}}


@router.put("/availability")
async def set_availability(body: AvailabilityUpdate, user: User = Depends(current_user),
                           session: AsyncSession = Depends(get_session)):
    if user.role != "STAFF" or user.staff_category != "DOCTOR":
        raise HTTPException(403, "Only doctors can set availability")
    seen = set()
    ordered = sorted(body.entries, key=lambda item: (item.weekday, item.starts_at))
    for previous, current in zip(ordered, ordered[1:]):
        if previous.weekday == current.weekday and current.starts_at < previous.ends_at:
            raise HTTPException(400, "Availability intervals cannot overlap")
    for item in body.entries:
        if item.ends_at <= item.starts_at or (item.weekday, item.starts_at) in seen:
            raise HTTPException(400, "Availability intervals must be unique and have positive duration")
        seen.add((item.weekday, item.starts_at))
    old = (await session.scalars(select(DoctorAvailability).where(DoctorAvailability.doctor_id == user.id))).all()
    for row in old:
        await session.delete(row)
    for item in body.entries:
        session.add(DoctorAvailability(doctor_id=user.id, weekday=item.weekday,
                                       starts_at=item.starts_at, ends_at=item.ends_at))
    await session.commit()
    return {"success": True, "data": {"intervals": len(body.entries)}, "metadata": {}}


@router.get("/availability")
async def get_availability(doctor_id: UUID, day: date, user: User = Depends(current_user),
                           session: AsyncSession = Depends(get_session)):
    doctor = await session.get(User, doctor_id)
    profile = await session.get(DoctorProfile, doctor_id)
    if not doctor or doctor.role != "STAFF" or doctor.staff_category != "DOCTOR" or not doctor.active or not profile or profile.verification_status != "VERIFIED":
        raise HTTPException(404, "Doctor not found")
    clinic_zone = ZoneInfo(get_settings().clinic_timezone)
    intervals = (await session.scalars(select(DoctorAvailability).where(
        DoctorAvailability.doctor_id == doctor.id, DoctorAvailability.weekday == day.weekday()))).all()
    bookings = (await session.scalars(select(Appointment).where(
        Appointment.doctor_id == doctor.id, Appointment.status.in_(ACTIVE_STATES),
        Appointment.starts_at >= datetime.combine(day, time.min, clinic_zone).astimezone(timezone.utc),
        Appointment.starts_at < datetime.combine(day + timedelta(days=1), time.min, clinic_zone).astimezone(timezone.utc)))).all()
    occupied = {item.starts_at for item in bookings}
    slots = []
    for interval in intervals:
        cursor = datetime.combine(day, interval.starts_at, clinic_zone)
        stop = datetime.combine(day, interval.ends_at, clinic_zone)
        while cursor + timedelta(minutes=30) <= stop:
            if cursor.astimezone(timezone.utc) not in occupied and cursor > datetime.now(clinic_zone):
                slots.append(cursor.isoformat())
            cursor += timedelta(minutes=30)
    return {"success": True, "data": {"doctor_id": str(doctor.id), "day": day.isoformat(),
            "timezone": get_settings().clinic_timezone, "slots": slots}, "metadata": {}}


@router.patch("/{appointment_id}", response_model=AppointmentPublic)
async def update_appointment(appointment_id: UUID, body: AppointmentUpdate,
                             user: User = Depends(current_user), session: AsyncSession = Depends(get_session)):
    appointment = await session.get(Appointment, appointment_id)
    if not appointment:
        raise HTTPException(404, "Appointment not found")
    permitted = {
        "PATIENT": {"CANCELLED"}, "STAFF_DOCTOR": {"BOOKED", "DECLINED", "CANCELLED", "COMPLETED"},
        "ADMIN": {"BOOKED", "DECLINED", "CANCELLED", "COMPLETED"},
        "STAFF": {"CHECKED_IN"},
    }
    owns = ((user.role == "PATIENT" and appointment.patient_id == user.id) or
            (user.role == "STAFF" and user.staff_category == "DOCTOR" and appointment.doctor_id == user.id) or
            (user.role == "STAFF" and appointment.staff_id == user.id) or user.role == "ADMIN")
    permission_key = "STAFF_DOCTOR" if user.role == "STAFF" and user.staff_category == "DOCTOR" else user.role
    if not owns or body.status not in permitted.get(permission_key, set()):
        raise HTTPException(403, "Appointment update is not authorized")
    if appointment.status not in ACTIVE_STATES:
        raise HTTPException(409, "Appointment is already closed")
    allowed_from = {
        "BOOKED": {"REQUESTED"}, "DECLINED": {"REQUESTED"}, "CHECKED_IN": {"BOOKED"},
        "COMPLETED": {"BOOKED", "CHECKED_IN"}, "CANCELLED": set(ACTIVE_STATES),
    }
    if appointment.status not in allowed_from.get(body.status, set()):
        raise HTTPException(409, "Invalid appointment status transition")
    if body.status == "BOOKED":
        relationship = await session.scalar(select(DoctorPatientRelationship).where(
            DoctorPatientRelationship.doctor_id == appointment.doctor_id,
            DoctorPatientRelationship.patient_id == appointment.patient_id))
        if relationship:
            relationship.active = True
        else:
            session.add(DoctorPatientRelationship(doctor_id=appointment.doctor_id,
                                                  patient_id=appointment.patient_id, active=True))
    appointment.status = body.status
    await session.commit()
    await session.refresh(appointment)
    return appointment
