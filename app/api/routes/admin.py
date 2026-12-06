from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import require_role
from app.core.security import hash_password
from app.db.models import Appointment, DoctorPatientRelationship, DoctorProfile, User
from app.db.session import get_session

router = APIRouter(prefix="/admin", tags=["administration"])


class RelationshipRequest(BaseModel):
    doctor_id: UUID
    patient_id: UUID


class DoctorVerification(BaseModel):
    specialty: str | None = None
    license_number: str = Field(min_length=3, max_length=100)


class StaffAccountRequest(BaseModel):
    email: EmailStr
    full_name: str = Field(min_length=1, max_length=200)
    password: str = Field(min_length=12, max_length=128)


class AppointmentAssignment(BaseModel):
    staff_id: UUID | None


@router.post("/staff", status_code=201)
async def create_staff(body: StaffAccountRequest, _: User = Depends(require_role("ADMIN")),
                       session: AsyncSession = Depends(get_session)):
    email = body.email.strip().lower()
    if "@" not in email or await session.scalar(select(User.id).where(User.email == email)):
        raise HTTPException(409, "Email is invalid or already registered")
    staff = User(email=email, full_name=body.full_name.strip(), password_hash=hash_password(body.password), role="STAFF")
    session.add(staff)
    await session.commit()
    return {"success": True, "data": {"id": str(staff.id), "email": staff.email, "role": staff.role}, "metadata": {}}


@router.patch("/appointments/{appointment_id}/staff")
async def assign_staff(appointment_id: UUID, body: AppointmentAssignment,
                       _: User = Depends(require_role("ADMIN")), session: AsyncSession = Depends(get_session)):
    appointment = await session.get(Appointment, appointment_id)
    if not appointment:
        raise HTTPException(404, "Appointment not found")
    if body.staff_id:
        staff = await session.get(User, body.staff_id)
        if not staff or staff.role != "STAFF" or not staff.active:
            raise HTTPException(400, "An active staff account is required")
    appointment.staff_id = body.staff_id
    await session.commit()
    return {"success": True, "data": {"appointment_id": str(appointment.id),
            "staff_id": str(appointment.staff_id) if appointment.staff_id else None}, "metadata": {}}


@router.post("/doctor-patient-relationships", status_code=201)
async def create_relationship(body: RelationshipRequest, _: User = Depends(require_role("ADMIN")),
                              session: AsyncSession = Depends(get_session)):
    doctor = await session.get(User, body.doctor_id)
    patient = await session.get(User, body.patient_id)
    profile = await session.get(DoctorProfile, body.doctor_id)
    if not doctor or doctor.role != "STAFF" or doctor.staff_category != "DOCTOR" or not profile or profile.verification_status != "VERIFIED" or not patient or patient.role != "PATIENT":
        raise HTTPException(400, "A doctor and a patient account are required")
    relationship = await session.scalar(select(DoctorPatientRelationship).where(
        DoctorPatientRelationship.doctor_id == doctor.id,
        DoctorPatientRelationship.patient_id == patient.id))
    if relationship:
        relationship.active = True
    else:
        relationship = DoctorPatientRelationship(doctor_id=doctor.id, patient_id=patient.id, active=True)
        session.add(relationship)
    await session.commit()
    return {"success": True, "data": {"id": str(relationship.id), "active": relationship.active}, "metadata": {}}


@router.delete("/doctor-patient-relationships/{relationship_id}")
async def revoke_relationship(relationship_id: UUID, _: User = Depends(require_role("ADMIN")),
                              session: AsyncSession = Depends(get_session)):
    relationship = await session.get(DoctorPatientRelationship, relationship_id)
    if not relationship:
        raise HTTPException(404, "Relationship not found")
    relationship.active = False
    await session.commit()
    return {"success": True, "data": {"active": False}, "metadata": {}}


@router.get("/doctors/pending")
async def pending_doctors(_: User = Depends(require_role("ADMIN")), session: AsyncSession = Depends(get_session)):
    rows = (await session.execute(select(User, DoctorProfile).join(DoctorProfile, DoctorProfile.user_id == User.id)
                                  .where(DoctorProfile.verification_status == "PENDING"))).all()
    return {"success": True, "data": [{"id": str(user.id), "email": user.email, "full_name": user.full_name,
            "verification_status": profile.verification_status} for user, profile in rows], "metadata": {}}


@router.post("/doctors/{doctor_id}/verify")
async def verify_doctor(doctor_id: UUID, body: DoctorVerification,
                        _: User = Depends(require_role("ADMIN")), session: AsyncSession = Depends(get_session)):
    doctor = await session.get(User, doctor_id)
    profile = await session.get(DoctorProfile, doctor_id)
    if not doctor or doctor.role != "STAFF" or doctor.staff_category != "DOCTOR" or not profile:
        raise HTTPException(404, "Doctor account not found")
    profile.specialty = body.specialty
    profile.license_number = body.license_number
    profile.verification_status = "VERIFIED"
    await session.commit()
    return {"success": True, "data": {"doctor_id": str(doctor.id), "verified": True}, "metadata": {}}
