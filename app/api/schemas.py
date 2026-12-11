from datetime import datetime, time
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, EmailStr, Field, model_validator


class UserCreate(BaseModel):
    email: EmailStr
    full_name: str = Field(min_length=1, max_length=200)
    password: str = Field(min_length=12, max_length=128)
    role: str = "PATIENT"
    invite_code: str | None = None


class UserPublic(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    email: str
    full_name: str
    role: str
    staff_category: str = "MEDICAL_STAFF"


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int
    refresh_token: str
    user: UserPublic


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=12000)
    conversation_id: UUID | None = None
    patient_id: UUID | None = None
    use_rag: bool = True
    use_llm: bool = True
    thinking_mode: bool = False
    provider: Literal["cloud", "local"] | None = None
    available_specialties: list[str] = Field(default_factory=list, max_length=100)
    document_ids: list[UUID] = Field(default_factory=list, max_length=5)
    authorized_context: str | None = Field(default=None, max_length=24000)


class EmrDraftRequest(BaseModel):
    notes: str = Field(min_length=1, max_length=12000)
    medical_history: str | None = Field(default=None, max_length=12000)


class RagRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=20)
    patient_id: UUID | None = None
    corpus: Literal["all", "medical_knowledge", "patient_records"] = "all"
    document_type: str | None = Field(default=None, min_length=1, max_length=50)
    date_from: datetime | None = None
    date_to: datetime | None = None

    @model_validator(mode="after")
    def validate_date_range(self):
        if self.date_from and self.date_to and self.date_from > self.date_to:
            raise ValueError("date_from must be earlier than or equal to date_to")
        return self


class ClinicalAnalysisRequest(BaseModel):
    patient_id: UUID
    question: str = Field(min_length=1, max_length=4000)


class ExecuteRequest(BaseModel):
    task: str
    message: str | None = None
    conversation_id: UUID | None = None
    patient_id: UUID | None = None
    document_id: UUID | None = None
    provider: Literal["cloud", "local"] | None = None
    corpus: Literal["all", "medical_knowledge", "patient_records"] = "all"


class KnowledgeBaseCreate(BaseModel):
    name: str = Field(min_length=2, max_length=200)
    visibility: str


class KnowledgeBaseBulkDelete(BaseModel):
    ids: list[UUID] = Field(min_length=1, max_length=100)


class RefreshRequest(BaseModel):
    refresh_token: str


class AppointmentCreate(BaseModel):
    doctor_id: UUID
    starts_at: datetime
    reason: str | None = Field(default=None, max_length=500)


class AppointmentUpdate(BaseModel):
    status: str


class AvailabilityEntry(BaseModel):
    weekday: int = Field(ge=0, le=6)
    starts_at: time
    ends_at: time


class AvailabilityUpdate(BaseModel):
    entries: list[AvailabilityEntry]


class AppointmentPublic(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    doctor_id: UUID
    patient_id: UUID
    staff_id: UUID | None
    starts_at: datetime
    ends_at: datetime
    reason: str | None
    status: str
