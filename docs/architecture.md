# Kiến trúc Nền tảng AI Chăm sóc Sức khỏe

## Các quyết định về kiến trúc

Bắt đầu như một khối kiến trúc nguyên khối: một triển khai FastAPI, một cơ sở dữ liệu PostgreSQL và các ranh giới mô-đun Python rõ ràng. Cổng thông tin bệnh nhân và bác sĩ gọi cùng một giao diện dịch vụ `/api/v1`. Mỗi khả năng được triển khai một lần trong các mô-đun Chat, RAG, OCR/Tài liệu và Vision dùng chung; một chủ thể được xác thực và một quyết định ủy quyền được truyền vào mọi hoạt động dịch vụ. Hành vi cụ thể theo vai trò nằm trong các chính sách, trình tạo ngữ cảnh, mẫu lời nhắc và sổ đăng ký công cụ được cho phép, không bao giờ nằm trong các giả định giao diện người dùng hoặc lời nhắc được sử dụng làm kiểm soát truy cập.

### Các công cụ AI dùng chung và hành vi nhận biết vai trò

Dịch vụ Chat chọn `PatientContextBuilder` hoặc `DoctorContextBuilder` và lời nhắc hệ thống phù hợp từ vai trò được xác thực. Chat có thể chạy độc lập; các lệnh gọi RAG, OCR và Vision tùy chọn là các công cụ được ủy quyền rõ ràng. RAG, OCR và Vision mỗi cái đều hiển thị một giao diện khả năng cho cả hai cổng thông tin. Yêu cầu của bệnh nhân bị giới hạn ở các nguồn công khai/được phê duyệt, tài liệu thuộc sở hữu và tài liệu được chia sẻ rõ ràng với họ. Yêu cầu của bác sĩ chỉ có thể bao gồm các nguồn được phê duyệt/nội bộ và hồ sơ bệnh nhân sau khi kiểm tra mối quan hệ bệnh nhân và quyền truy cập tài nguyên. NHÂN VIÊN và QUẢN TRỊ VIÊN chỉ nhận được các quyền đã được cấu hình. Văn bản được truy xuất là bằng chứng không đáng tin cậy và không thể thay thế chính sách hệ thống. Nội dung lâm sàng được tạo ra được gắn nhãn là hỗ trợ, bao gồm nguồn/độ tin cậy nếu có và không phải là chẩn đoán hoặc quyết định lâm sàng cuối cùng.

### Mô hình dữ liệu mục tiêu hoàn chỉnh

Tất cả các thực thể sử dụng khóa chính UUID và dấu thời gian tạo/cập nhật UTC; các thao tác đọc và thay đổi nhạy cảm tạo ra các sự kiện kiểm toán. Việc triển khai sẽ giới thiệu các nhóm này một cách tăng dần:

| Nhóm | Thực thể và mối quan hệ |

|---|---|

| Danh tính | `users` có danh tính đăng nhập duy nhất và mã băm mật khẩu; `roles` và `permissions` là nhiều-nhiều thông qua `user_roles` và `role_permissions`. Hồ sơ là `patient_profiles` / `doctor_profiles` một-một được liên kết với người dùng. `doctor_patient_relationships` liên kết hồ sơ bác sĩ và bệnh nhân với trạng thái, phạm vi và ngày hiệu lực. |
| Trò chuyện | `conversations` thuộc về một người dùng và tùy chọn một ngữ cảnh bệnh nhân; `messages` thuộc về các cuộc trò chuyện và có vai trò/nội dung/siêu dữ liệu được sắp xếp; Các `memories` (bộ nhớ) được giới hạn phạm vi dựa trên chủ sở hữu và các chính sách/sự đồng ý; các `prompt_templates` (mẫu câu lệnh) được quản lý theo phiên bản dựa trên vai trò và tác vụ. |
| Kiến thức / RAG | Các `knowledge_bases` (cơ sở tri thức) có thuộc tính về khả năng hiển thị/loại hình và chủ sở hữu; `knowledge_base_permissions` cấp quyền truy cập ở cấp độ thực thể (principal); các `documents` (tài liệu) chuẩn bao gồm thông tin về chủ sở hữu, tham chiếu lưu trữ, phân loại, phiên bản, trạng thái và chính sách chia sẻ. Các `document_chunks` (phân đoạn tài liệu) thuộc về các tài liệu cụ thể và chứa siêu dữ liệu về trang/vị trí (offset); các vector nhúng (vector embeddings) được lưu trữ cùng với các phân đoạn này trong pgvector. Một tài liệu được chia sẻ giữa quy trình OCR và quy trình lập chỉ mục (indexing) thay vì bị sao chép. |
| Xử lý | `document_processing_jobs` (tác vụ xử lý tài liệu) tham chiếu đến một tài liệu và theo dõi quy trình/trạng thái; `ocr_results` (kết quả OCR) tham chiếu đến tác vụ/tài liệu, phiên bản trích xuất, các trường dữ liệu có cấu trúc và độ tin cậy; `vision_analysis_jobs` (tác vụ phân tích thị giác) tham chiếu đến tài liệu gốc hoặc đối tượng được bảo vệ cùng với người yêu cầu; `vision_analysis_results` (kết quả phân tích thị giác) tham chiếu đến tác vụ tương ứng, ghi lại thông tin về mô hình/phiên bản, kết quả đầu ra sơ bộ có cấu trúc và trạng thái xem xét. |
| Nền tảng / Kiểm toán | `model_configs` lưu trữ các thiết lập về nhà cung cấp/mô hình (không bao gồm thông tin bảo mật); `model_usage_logs`, `agent_executions`, `tool_executions` và `audit_logs` ghi lại các siêu dữ liệu giới hạn, bao gồm tác nhân thực hiện, tài nguyên, kết quả, thời gian và ID tương quan (correlation ID) — mặc định không chứa nội dung y tế thô. |

Sử dụng khóa ngoại (foreign keys) và chỉ mục (indexes) cho các trường liên quan đến quyền sở hữu, trạng thái quan hệ, khả năng hiển thị tài liệu, trạng thái tác vụ và dấu thời gian. PostgreSQL đóng vai trò là nguồn dữ liệu chính (source of truth). Trong môi trường phát triển cục bộ, tệp tin được lưu trữ trên ổ đĩa; khi triển khai thực tế, hệ thống có thể sử dụng S3/MinIO thông qua bộ điều hợp lưu trữ (storage adapter). RabbitMQ được sử dụng để quản lý các tác vụ xử lý tài liệu bền vững (durable jobs). Cơ chế lưu trữ đệm (caching) bằng Redis hiện chưa được kích hoạt. pgvector được dùng để lưu trữ các vector nhúng 1024 chiều cùng với các phân đoạn tài liệu.

### Giao diện nhà cung cấp (Provider interfaces)

Các dịch vụ nghiệp vụ phụ thuộc vào các giao thức năng lực (capability protocols) thay vì phụ thuộc trực tiếp vào nhà cung cấp cụ thể: `LLMProvider.generate/stream/tool_call/health_check`; `EmbeddingProvider.embed_text/embed_documents`; `RerankerProvider.rerank`; `VisionProvider.analyze_image/detect_objects`; và `OCRProvider.extract_text/extract_structured_data`. Bộ điều hợp hiện tại cho LLM/nhúng/mô tả hình ảnh sử dụng API tương thích với OpenAI. Tesseract xử lý nhận dạng ký tự quang học (OCR); YOLO là bộ phát hiện cục bộ tùy chọn; sắp xếp lại từ vựng lai là mặc định với bộ mã hóa chéo chuyển đổi câu tùy chọn. Cài đặt nhà cung cấp chọn mô hình; bí mật chỉ đến từ môi trường/kho lưu trữ bí mật. Các cuộc gọi nhà cung cấp được lưu trữ bị chặn cho đến khi triển khai cho phép chia sẻ dữ liệu bên ngoài một cách rõ ràng.

### Các phụ thuộc mô-đun

`api -> dịch vụ ứng dụng -> chính sách/giao diện miền -> bộ điều hợp cơ sở hạ tầng`. Danh tính cung cấp chủ thể được xác thực; ủy quyền là một dịch vụ miền được chia sẻ được sử dụng trước khi truy vấn kho lưu trữ, đọc đối tượng, truy xuất và thực thi công cụ. Chat có thể phụ thuộc vào giao diện RAG/OCR/Vision thông qua trình điều phối/đăng ký công cụ, trong khi các công cụ đó không phụ thuộc vào Chat.