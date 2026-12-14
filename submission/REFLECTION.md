# Phản tư và khai báo sử dụng AI · Lab Day 27

## 1. Khai báo sử dụng công cụ AI

- Công cụ đã dùng (ghi `Không sử dụng` nếu tự làm hoàn toàn): Trợ lý AI lập trình (opencode) hỗ trợ đọc tài liệu, dựng khung hàm và gỡ lỗi.
- Mục đích sử dụng (giải thích khái niệm, gợi ý cú pháp NumPy, rà lỗi test...): Tóm tắt yêu cầu từ các tệp `.md`, gợi ý cú pháp NumPy vector hoá, giải thích các khái niệm IoU/ESS/ECE/Targeted DR, và rà thông báo lỗi pytest; toàn bộ mã và số liệu do tôi chạy lại kiểm chứng.

## 2. Kiểm chứng độc lập

- Nêu ít nhất một kết quả hoặc đoạn mã bạn đã tự kiểm chứng bằng số đo / test (và nếu công cụ AI từng gợi ý sai, nêu rõ chỗ sai và cách phát hiện): Tôi tự chạy `python run.py check CP1`…`CP5` (tất cả `ĐẠT`), `python run.py all` (cả 5 bước `ok`) và `python evaluate.py` để đối chiếu từng điểm: 70/70 điểm máy chấm công khai. Một gợi ý AI ban đầu dùng `len(gen_pack["label"])` để lấy tổng số mẫu trong `filter_label_trust` đã bị tôi phát hiện là sai khi chạy `evaluate.py`: bài unit test của grader truyền `gen_pack` không có khoá `"label"` nên báo `KeyError: 'label'` và mất 3 điểm (R2.filter_label_trust). Tôi sửa lại lấy `total = len(verifier_scores)` — độ dài mảng luôn có — rồi chạy lại `evaluate.py`, dòng R2 chuyển từ `0.0/3.0` thành `3.0/3.0`, nâng tổng điểm từ 67/70 lên 70/70. Tôi cũng kiểm tra thủ công dấu của `optimism_gap` (phải dương khi bản leaky cao hơn) và ví dụ ESS trên Slide 95 (≈467,25) để xác nhận công thức.
