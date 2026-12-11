import json
import re
import unicodedata
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.providers.ai import provider


class TriageResult(BaseModel):
    intent: Literal["medical_question", "hospital_info", "patient_record", "symptoms", "appointment", "other"] = "other"
    urgency: Literal["emergency", "urgent", "routine", "unknown"] = "unknown"
    symptoms: list[str] = Field(default_factory=list, max_length=8)
    reason: str = Field(default="", max_length=500)
    recommended_action: str = Field(default="", max_length=500)
    suggested_department: str | None = Field(default=None, max_length=200)
    triage_source: Literal["model_assisted", "emergency_rule", "fallback"] = "model_assisted"

    @field_validator("symptoms")
    @classmethod
    def clean_symptoms(cls, items: list[str]) -> list[str]:
        cleaned = []
        for item in items:
            if isinstance(item, str) and item.strip():
                value = item.strip()[:120]
                if value not in cleaned:
                    cleaned.append(value)
        return cleaned[:8]

    @field_validator("reason", "recommended_action")
    @classmethod
    def clean_text(cls, value: str) -> str:
        return value.strip()


# Match on accent-folded text so Vietnamese spelling variants do not bypass
# the conservative safety rules. Labels shown to users retain Vietnamese accents.
EMERGENCY_PATTERNS = (
    ("kho tho nang", "Khó thở nặng"),
    ("kho tho du doi", "Khó thở dữ dội"),
    ("kho tho nghiem trong", "Khó thở nghiêm trọng"),
    ("tho hon hen", "Thở hổn hển"),
    ("khong tho duoc", "Không thở được"),
    ("tho khong ra", "Thở không ra"),
    ("dau nguc du doi", "Đau ngực dữ dội"),
    ("dot quy", "Dấu hiệu nghi đột quỵ"),
    ("meo mieng dot ngot", "Méo miệng đột ngột"),
    ("noi kho dot ngot", "Nói khó đột ngột"),
    ("liet nua nguoi", "Yếu liệt đột ngột"),
    ("yeu mot ben nguoi", "Yếu liệt đột ngột"),
    ("khong nhac duoc tay", "Yếu liệt đột ngột"),
    ("bat tinh", "Mất ý thức"),
    ("ngat", "Mất ý thức"),
    ("hon me", "Mất ý thức"),
    ("khong tinh lai", "Không tỉnh lại"),
    ("co giat", "Co giật"),
    ("chay mau khong cam", "Chảy máu không cầm"),
    ("chay mau o at", "Chảy máu nhiều"),
    ("ho ra mau", "Ho ra máu"),
    ("non ra mau", "Nôn ra máu"),
    ("soc phan ve", "Nghi phản vệ"),
    ("sung luoi kho tho", "Sưng lưỡi kèm khó thở"),
    ("sung mat kho tho", "Sưng mặt kèm khó thở"),
    ("di ung nang kho tho", "Dị ứng nặng kèm khó thở"),
    ("nghen khong tho duoc", "Nghẹn, không thở được"),
    ("muon tu tu", "Nguy cơ tự làm hại bản thân"),
    ("tu tu ngay", "Nguy cơ tự làm hại bản thân"),
)


def _normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    without_marks = "".join(char for char in decomposed if not unicodedata.combining(char))
    return re.sub(r"\s+", " ", without_marks.replace("đ", "d").replace("Đ", "d")).strip()


def _is_negated(text: str, start: int) -> bool:
    prefix = text[max(0, start - 36):start]
    return bool(re.search(
        r"(?:khong|chua|het)\s+(?:(?:bi|co|con|gap)\s+)?(?:(?:dau hieu|trieu chung)\s+)?$",
        prefix,
    ))


def _emergency_signal(text: str) -> str | None:
    normalized = _normalize(text)
    if re.match(
        r"^(?:(?:cho toi (?:hoi|biet) )?(?:dau hieu|trieu chung) |"
        r"(?:dot quy|phan ve) la gi\b)",
        normalized,
    ):
        return None
    for phrase, label in EMERGENCY_PATTERNS:
        start = normalized.find(phrase)
        if start >= 0 and not _is_negated(normalized, start):
            return label
    return None


def _parse_model_json(answer: str) -> dict:
    decoder = json.JSONDecoder()
    for index, char in enumerate(answer):
        if char == "{":
            try:
                parsed, _ = decoder.raw_decode(answer[index:])
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                return parsed
    raise ValueError("Model did not return a JSON object")


def _safe_fallback() -> dict:
    return TriageResult(
        intent="other", urgency="unknown", symptoms=[],
        reason="Chưa đủ thông tin để phân loại an toàn.",
        recommended_action=(
            "Nếu triệu chứng nặng lên hoặc bạn lo ngại, hãy liên hệ cơ sở y tế. "
            "Nếu có dấu hiệu nguy hiểm tức thời, hãy gọi cấp cứu tại địa phương."
        ),
        suggested_department=None, triage_source="fallback",
    ).model_dump()


async def classify_patient_message(message: str, specialties: list[str],
                                   provider_name: str | None = None) -> dict:
    signal = _emergency_signal(message)
    if signal:
        return TriageResult(
            intent="symptoms", urgency="emergency", symptoms=[signal],
            reason="Có dấu hiệu có thể cần cấp cứu ngay; chatbot không thể xác định nguyên nhân.",
            recommended_action=(
                "Gọi 115 tại Việt Nam hoặc số cấp cứu tại nơi bạn đang ở, "
                "hoặc đến khoa cấp cứu ngay. Đừng chờ chatbot trả lời thêm."
            ),
            suggested_department=None, triage_source="emergency_rule",
        ).model_dump()

    allowed_specialties = [name.strip() for name in specialties if name.strip()]
    prompt = {
        "task": (
            "Nhận diện ý định tin nhắn. Chỉ phân loại triệu chứng khi người dùng mô tả "
            "triệu chứng của mình/người cần khám hoặc yêu cầu đặt khám. Không coi câu hỏi "
            "về phòng khám, hồ sơ hay kiến thức là triệu chứng."
        ),
        "rules": [
            "intent phải là medical_question, hospital_info, patient_record, symptoms, appointment hoặc other.",
            "Chỉ dùng thông tin người bệnh nói trong tin nhắn hiện tại; không suy diễn bệnh hoặc triệu chứng.",
            "urgency chỉ là emergency, urgent, routine hoặc unknown; nếu không chắc, chọn unknown.",
            "Không chẩn đoán, kê thuốc hoặc dùng điểm xác suất.",
            "suggested_department phải khớp chính xác một tên trong danh sách chuyên khoa, nếu phù hợp; nếu không, null.",
            "Trả JSON với intent, urgency, symptoms (mảng chuỗi), reason, recommended_action, suggested_department.",
            "reason và recommended_action viết ngắn gọn bằng tiếng Việt.",
        ],
        "available_specialties": allowed_specialties,
        "patient_message": message,
    }
    try:
        answer, _ = await provider.generate(
            [
                {"role": "system", "content": (
                    "Bạn chỉ tạo phân loại sơ bộ để điều hướng chăm sóc. Không chẩn đoán. "
                    "Tuân thủ JSON được yêu cầu."
                )},
                {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
            ],
            provider_name,
        )
        result = TriageResult.model_validate(_parse_model_json(answer))
        if result.intent not in {"symptoms", "appointment"}:
            result.suggested_department = None
            result.urgency = "unknown"
        if result.suggested_department not in allowed_specialties:
            result.suggested_department = None
        result.triage_source = "model_assisted"
        return result.model_dump()
    except Exception:
        return _safe_fallback()
