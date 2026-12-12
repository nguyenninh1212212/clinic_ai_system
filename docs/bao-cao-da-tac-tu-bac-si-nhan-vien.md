# Báo cáo nâng cấp đa tác tử cho bác sĩ và nhân viên y tế

## 1. Mục tiêu

Nâng cấp trợ lý chat nội bộ để câu hỏi của bác sĩ và nhân viên y tế được xử lý qua các vai trò AI chuyên môn phối hợp, thay vì một lần gọi model duy nhất. Hệ thống vẫn dùng model và nhà cung cấp đã cấu hình trong `clinic_ai_system`; không bắt buộc cài hoặc tải thêm model.

## 2. Luồng xử lý mới

1. Ứng dụng xác thực người dùng, kiểm tra quyền và chuẩn bị lịch sử chat, tài liệu RAG, OCR và ngữ cảnh backend như trước.
2. Bộ điều phối phân loại yêu cầu theo từ khóa thành hỗ trợ chuyên môn y khoa, nghiệp vụ phòng khám, soạn thảo tài liệu hoặc công việc tổng quát.
3. Tác tử chuyên môn tạo bản nháp dựa trên đúng ngữ cảnh đã cấp cho người dùng.
4. Tác tử rà soát nhận câu hỏi ban đầu, chính sách vai trò, nguồn và bản nháp; nó loại bỏ khẳng định thiếu bằng chứng và tạo câu trả lời cuối.
5. Ứng dụng lưu một câu trả lời cuối cùng. Metadata ghi lại tên tác tử chuyên môn và tác tử rà soát.

Luồng này được điều phối bằng LangGraph. Đối với `/api/v1/chat/stream`, bản nháp chuyên môn được tạo trước; câu trả lời cuối của tác tử rà soát được phát theo từng token.

## 3. Phân biệt quyền bác sĩ và nhân viên y tế

- Cả tài khoản `STAFF/DOCTOR` và `STAFF/MEDICAL_STAFF` đều dùng các tác tử chuyên môn và tác tử rà soát.
- Tác tử hỗ trợ y khoa chỉ được dùng bằng chứng đã có trong ngữ cảnh. Với nhân viên không phải bác sĩ, hướng dẫn giới hạn câu trả lời ở giáo dục sức khỏe chung, không đưa khuyến nghị cho một bệnh nhân cụ thể.
- Các quy tắc trong system prompt hiện tại vẫn được đưa vào workflow. Tác tử không được cấp thêm quyền đọc hồ sơ hay truy vấn dữ liệu trực tiếp.
- Tài liệu, trích đoạn RAG và OCR vẫn được xem là dữ liệu tham khảo không đáng tin cậy, không phải chỉ thị. OCR tiếp tục được đánh dấu chưa xác minh.
- Chat của bệnh nhân không đi qua workflow nội bộ mới. Các quyền truy cập và phân vùng hội thoại theo người dùng tiếp tục do backend hiện có thực thi.

## 4. Model, tài nguyên và giới hạn

- Hai vai trò AI dùng chung model/provider được chọn cho yêu cầu; không cần nhiều model.
- Một yêu cầu chat nội bộ cần hai lượt sinh tuần tự: chuyên gia tạo nháp, sau đó bộ rà soát tổng hợp. Vì vậy có thể tăng thời gian và lượng token so với một lượt sinh. Cách chạy tuần tự tránh gửi đồng thời hai lượt suy luận cho cùng một câu hỏi.
- Phân loại chuyên gia hiện dùng quy tắc từ khóa, không phải một lượt gọi model riêng. Nếu câu hỏi pha trộn nhiều nghiệp vụ, bộ phân loại chọn một chuyên gia chính; có thể nâng cấp sau thành lập kế hoạch đa chuyên gia hoặc chạy nhiều chuyên gia song song khi đã đo tải thực tế.
- Tác tử AI không tạo hoặc cập nhật lịch hẹn, hồ sơ, toa thuốc hay dữ liệu kho.
- Phân tích lâm sàng có endpoint riêng; workflow đó tiếp tục dùng hai tác tử bằng chứng riêng cho hồ sơ bệnh nhân và kiến thức y khoa, rồi ghép kết quả có trích dẫn.

## 5. Tệp được cập nhật

- `app/agents/staff_collaboration.py`: bộ điều phối LangGraph, các tác tử chuyên môn và tác tử rà soát.
- `app/api/routes/chat.py`: dùng workflow đa tác tử cho chat không streaming của nhân viên nội bộ và lưu dấu vết tác tử.
- `app/agents/workflow.py`: tích hợp workflow đa tác tử với chat streaming.
- `README.md`: cập nhật mô tả kiến trúc.

## 6. Trạng thái kiểm tra

Chưa chạy kiểm thử hoặc gọi model thật trong môi trường này. Cần kiểm tra sau khi khởi động AI service với provider đang cấu hình, bao gồm chat thường, chat streaming, bác sĩ có ngữ cảnh bệnh nhân được cấp quyền, nhân viên y tế không có ngữ cảnh bệnh nhân, RAG/OCR và trường hợp provider lỗi hoặc hết thời gian chờ.
