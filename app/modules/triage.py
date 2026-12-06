import json
import re

from app.providers.ai import provider


EMERGENCY_PATTERNS = (
    ("khó thở nặng", "Khó thở nặng"),
    ("khó thở dữ dội", "Khó thở dữ dội"),
    ("khó thở nghiêm trọng", "Khó thở nghiêm trọng"),
    ("thở hổn hển", "Thở hổn hển"),
    ("không thở được", "Không thở được"),
    ("thở không ra", "Thở không ra"),
    ("đau ngực dữ dội", "Đau ngực dữ dội"),
    ("đau tức ngực", "Đau tức ngực"),
    ("đột quỵ", "Dấu hiệu nghi đột quỵ"),
    ("méo miệng", "Méo miệng đột ngột"),
    ("nói khó", "Nói khó đột ngột"),
    ("nói đớ", "Nói đớ đột ngột"),
    ("liệt nửa người", "Yếu liệt đột ngột"),
    ("yếu một bên người", "Yếu liệt đột ngột"),
    ("không nhấc được tay", "Yếu liệt đột ngột"),
    ("bất tỉnh", "Mất ý thức"),
    ("ngất", "Mất ý thức"),
    ("hôn mê", "Mất ý thức"),
    ("không tỉnh lại", "Không tỉnh lại"),
    ("co giật", "Co giật"),
    ("chảy máu không cầm", "Chảy máu không cầm"),
    ("chảy máu ồ ạt", "Chảy máu nhiều"),
    ("ho ra máu", "Ho ra máu"),
    ("nôn ra máu", "Nôn ra máu"),
    ("sốc phản vệ", "Nghi phản ứng dị ứng nghiêm trọng"),
    ("sưng lưỡi, khó thở", "Sưng lưỡi kèm khó thở"),
    ("sưng mặt, khó thở", "Sưng mặt kèm khó thở"),
    ("dị ứng nặng khó thở", "Dị ứng nặng kèm khó thở"),
    ("nghẹn không thở được", "Nghẹn, không thở được"),
    ("muốn tự tử", "Nguy cơ tự làm hại bản thân"),
    ("tự tử ngay", "Nguy cơ tự làm hại bản thân"),
)


def _emergency_signal(text: str) -> str | None:
    normalized = re.sub(r"\s+", " ", text.casefold())
    for phrase, label in EMERGENCY_PATTERNS:
        start = normalized.find(phrase)
        if start < 0:
            continue
        prefix = normalized[max(0, start - 24):start]
        # Ignore a clearly negated symptom in the same short phrase. This is a
        # conservative heuristic, so uncertain phrasing is left for the model.
        if re.search(r"(?:không|chưa|hết)\s+(?:bị\s+|có\s+|còn\s+)?$", prefix):
            continue
        return label
    return None


async def classify_patient_message(message: str, specialties: list[str],
                                   provider_name: str | None = None) -> dict:
    signal = _emergency_signal(message)
    if signal:
        return {
            "intent": "symptoms",
            "urgency": "emergency",
            "symptoms": [signal],
            "reason": "Có dấu hiệu có thể cần cấp cứu ngay; chatbot không thể xác định nguyên nhân.",
            "recommended_action": "Gọi 115 tại Việt Nam hoặc số cấp cứu tại nơi bạn đang ở, hoặc đến khoa cấp cứu ngay. Không chờ chatbot trả lời thêm.",
            "suggested_department": None,
            "triage_source": "emergency_rule",
        }

    allowed_specialties = [name.strip() for name in specialties if name.strip()]
    prompt = {
        "task": "Nhận diện ý định tin nhắn; chỉ phân loại triệu chứng khi người dùng mô tả triệu chứng hoặc yêu cầu đặt khám. Không coi câu hỏi về bệnh viện, hồ sơ hay kiến thức là triệu chứng.",
        "rules": [
            "intent phải là medical_question, hospital_info, patient_record, symptoms, appointment hoặc other.",
            "Câu hỏi về lượt khám, đơn thuốc, kết quả hoặc hồ sơ là patient_record; giờ mở cửa, dịch vụ và thủ tục là hospital_info; kiến thức y khoa chung là medical_question.",
            "Chỉ chọn symptoms khi người dùng nêu triệu chứng của mình/người cần khám. Chỉ đề xuất khoa khi intent là symptoms hoặc appointment; với intent khác đặt suggested_department=null và urgency=unknown.",
            "Chỉ dùng thông tin người bệnh nói trong tin nhắn hiện tại; không suy diễn bệnh hoặc triệu chứng.",
            "urgency chỉ được là emergency, urgent, routine hoặc unknown. Nếu thiếu dữ kiện hoặc không chắc, chọn unknown.",
            "Chỉ chọn emergency khi mô tả rõ nguy hiểm tức thời; nếu vậy khuyên gọi cấp cứu địa phương ngay.",
            "Không kê thuốc, không kết luận bệnh, không dùng điểm số xác suất.",
            "suggested_department phải khớp chính xác một tên trong danh sách khoa được cung cấp, nếu phù hợp; nếu không, null.",
            "Trả về JSON thuần theo đúng các khóa: intent, urgency, symptoms (mảng chuỗi), reason, recommended_action, suggested_department.",
            "Viết reason và recommended_action bằng tiếng Việt ngắn gọn, khuyên khám chuyên môn khi cần.",
        ],
        "available_specialties": allowed_specialties,
        "patient_message": message,
    }
    try:
        answer, _ = await provider.generate(
            [
                {"role": "system", "content": "Bạn chỉ tạo bản phân loại sơ bộ để điều hướng chăm sóc. Không chẩn đoán. Tuân thủ JSON được yêu cầu."},
                {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
            ],
            provider_name,
        )
        start, end = answer.find("{"), answer.rfind("}")
        parsed = json.loads(answer[start:end + 1]) if start >= 0 and end >= start else {}
        urgency = parsed.get("urgency")
        if urgency not in {"emergency", "urgent", "routine", "unknown"}:
            raise ValueError("Invalid triage urgency")
        symptoms = parsed.get("symptoms", [])
        if not isinstance(symptoms, list):
            symptoms = []
        department = parsed.get("suggested_department")
        intent = parsed.get("intent")
        if intent not in {"medical_question", "hospital_info", "patient_record", "symptoms", "appointment", "other"}:
            intent = "other"
        if intent not in {"symptoms", "appointment"}:
            department = None
            urgency = "unknown"
        if department not in allowed_specialties:
            department = None
        return {
            "intent": intent,
            "urgency": urgency,
            "symptoms": [item.strip()[:120] for item in symptoms
                         if isinstance(item, str) and item.strip()][:8],
            "reason": str(parsed.get("reason", ""))[:500],
            "recommended_action": str(parsed.get("recommended_action", ""))[:500],
            "suggested_department": department,
            "triage_source": "model_assisted",
        }
    except Exception:
        return {
            "intent": "other",
            "urgency": "unknown",
            "symptoms": [],
            "reason": "Chưa đủ thông tin để phân loại an toàn.",
            "recommended_action": "Nếu triệu chứng nặng lên hoặc bạn lo ngại, hãy liên hệ cơ sở y tế; trường hợp nguy hiểm tức thời, gọi cấp cứu địa phương.",
            "suggested_department": None,
            "triage_source": "fallback",
        }
