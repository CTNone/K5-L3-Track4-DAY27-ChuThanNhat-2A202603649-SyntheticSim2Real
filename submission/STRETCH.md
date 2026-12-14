# Phần mở rộng (Stretch) · Lab Day 27

- **MSHV:** 2A202603649
- **Họ và tên:** Chu Thân Nhất
- **Lớp:** L3

## ST1 · Hiệu chỉnh ngưỡng Label Trust từ tập kiểm tay

**Mục tiêu:** thay ngưỡng cố định `(min_iou=0.60, min_score=0.55)` bằng ngưỡng chọn tự động trên 60 mẫu kiểm tay (`audit_mask`, `audit_is_clean`) sao cho `clean_precision_kept >= 0.98` và giữ được nhiều mẫu nhất, rồi đo lại Recall `night_rain` ở CP5.

**Cách làm:** quét lưới `min_iou ∈ {0.50, 0.55, 0.60, 0.65, 0.70}` × `min_score ∈ {0.45, 0.50, 0.55, 0.60, 0.65}`, mỗi ứng viên chạy `filter_label_trust` + `audit_filter_quality`; chỉ nhận ứng viên đạt `clean_precision_kept >= 0.98`, sau đó chọn ứng viên giữ nhiều mẫu nhất (hoà thì ưu tiên `dirty_rejection_recall` cao hơn). Với ngưỡng thắng, chạy lại toàn bộ pipeline CP2→CP5 (dedup/decontaminate → sanitize sim → Targeted DR → quét `α`) để đo Recall `night_rain`.

**Kết quả (dữ liệu `MSHV=2A202603649`):**

| Cấu hình | Mẫu giữ | Clean precision | Dirty rejection | Còn sau dedup | `α*` | Recall `night_rain` |
|---|---|---|---|---|---|---|
| Mặc định (0.60, 0.55) | 440/640 | 1.000 | 1.000 | 337 | 0.45 | 0.983 |
| Tối ưu (0.50, 0.45) | 440/640 | 1.000 | 1.000 | 337 | 0.45 | 0.983 |

**Kết luận:** trên gói dữ liệu này, ngưỡng mặc định đã nằm trên "đoạn bằng phẳng" của đường precision–retention: hạ ngưỡng xuống (0.50, 0.45) không giữ thêm mẫu nào mà vẫn đạt precision 1.000. Vì vậy `Δ recall = +0.000`; giá trị của ST1 là tạo quy trình tự động kiểm chứng rằng ngưỡng cố định đang hợp lý, và có thể tái dùng cho gói dữ liệu khác có nhiễu nhãn cao hơn.

**Chạy lại:** `python stretch/tune_trust.py`

## ST2 · Hard-example curation tiết kiệm ngân sách

**Mục tiêu:** so sánh *chọn ngẫu nhiên 50%* và *hard-mining 50%* mẫu tổng hợp đã làm sạch ở cùng ngân sách huấn luyện.

**Cách làm:** dựng lại kho tổng hợp CP5 (gen đã lọc + dedup, sim đã sanitize + Targeted DR; tổng 744 mẫu). Huấn luyện `det-v1` trên `real_train`, tính `|p - 0.5|` cho từng mẫu, giữ 372 mẫu gần biên quyết định nhất (`|p - 0.5|` nhỏ nhất) cho nhánh hard-mining; nhánh đối chứng lấy 372 mẫu ngẫu nhiên (seed `202603649`). Cả hai nhánh quét cùng dãy `α` bằng `make_same_budget_mix` và cùng ngân sách tổng trọng số.

**Kết quả:**

| `α` | Random NR recall | Random `day_clear_f1` | Hard NR recall | Hard `day_clear_f1` |
|---|---|---|---|---|
| 0.00 | 0.533 | 0.969 | 0.533 | 0.969 |
| 0.10 | 0.850 | 0.960 | 0.833 | 0.957 |
| 0.20 | 0.900 | 0.960 | 0.883 | 0.958 |
| 0.30 | 0.933 | 0.958 | 0.900 | 0.958 |
| 0.45 | 0.967 | 0.947 | 0.967 | 0.952 |
| 0.65 | 0.983 | 0.929 | 0.967 | 0.946 |
| 0.85 | 1.000 | 0.842 | 0.983 | 0.877 |

**Kết luận:** trên split này, hard-mining không vượt random về đỉnh Recall `night_rain` (0.983 so với 1.000, `Δ = -0.017`) nhưng giữ `day_clear_f1` tốt hơn rõ rệt ở `α` cao (0.877 so với 0.842 tại `α = 0.85`; 0.946 so với 0.929 tại `α = 0.65`). Nói cách khác, chọn mẫu gần biên giúp giảm quên nhóm ban ngày khi tăng tỷ lệ tổng hợp, đổi lại mất một phần recall ca hiếm. Vì vậy hard-mining nên dùng kèm ràng buộc bảo vệ `day_clear_f1` thay vì thay thế hoàn toàn chọn ngẫu nhiên.

**Chạy lại:** `python stretch/hard_mining.py`

## Tệp minh chứng

- `stretch/tune_trust.py` — ST1.
- `stretch/hard_mining.py` — ST2.
- Hai script chỉ đọc `data/my_data/` và in kết quả ra stdout; không sửa `results/` do `python run.py all` sinh ra.
