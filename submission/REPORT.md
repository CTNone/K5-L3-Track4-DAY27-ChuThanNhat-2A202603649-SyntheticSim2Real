# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV:** 2A202603649
- **Họ và tên:** Chu Thân Nhất
- **Lớp (L3/L4):** L3

## 1. Dự đoán

Điền 5 dự đoán **trước khi** chạy `python run.py all` (kiểm tra bằng `python run.py check CP0`):

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Khi chia tập ngẫu nhiên theo từng khung hình thay vì theo cảnh video (`scene_id`), Recall nhóm đêm mưa trên tập kiểm định sẽ thay đổi theo chiều nào và vì sao? | Tăng (bị thổi phồng) vì các khung liền kề của cùng một cảnh nằm ở cả train lẫn val; mô hình đã thấy gần như y hệt khung kiểm định nên recall đêm mưa cao ảo, không phản ánh năng lực thật. |
| 2 | Nếu trộn thẳng lô dữ liệu AI sinh (`gen_pool`) chưa qua kiểm chứng nhãn vào tập huấn luyện, chuyện gì xảy ra với Recall đêm mưa và ban ngày? | Recall đêm mưa có thể nhích lên nhưng không bền; các nhãn ảo giác (thiếu vật, lệch hộp, vật ma) làm mô hình học sai nên Precision/F1 ban ngày giảm do báo động giả tăng. |
| 3 | Lặp lại (oversample) 24 khung đêm mưa thật lên 15 lần có mang lại lượng thông tin tương đương 360 mẫu mới độc lập không? | Không. Oversample chỉ lặp lại thông tin cũ, không tạo mẫu độc lập mới; ESS (Kish) thấp hơn rất nhiều so với 360 lượt danh nghĩa và bị chặn bởi tương quan giữa các bản sao. |
| 4 | Trong hai cách sửa dữ liệu 3D Simulator: thêm nhiễu thật rộng (rớt tín hiệu 78 %, nhiễu biên độ ±340 %) hay thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn, cách nào cho kết quả tốt hơn trên dữ liệu thật? | Nhiễu khớp thống kê log thật (Targeted DR) tốt hơn: nó căn đúng thang đo và tỷ lệ dropout thực tế; nhiễu quá rộng (wide DR) phá đặc trưng hữu ích nên recall đêm mưa tệ đi. |
| 5 | Khi tăng tỷ lệ dữ liệu tổng hợp sạch `α` lên rất cao (85 %), chỉ số nào sẽ cảnh báo hiện tượng quên nhóm cũ (catastrophic forgetting) trên tập kiểm định thật? | `day_clear_f1` (kèm `day_clear_recall`/precision và FPR ban ngày) sẽ giảm rõ rệt, cảnh báo quên nhóm cũ; `macro_recall` và recall đêm mưa có thể vẫn cao nên dễ che mất. |

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

- Recall `v1` khi chia đúng theo cảnh (`honest_split`): ban ngày `day_clear` = **0,950**, đêm mưa `night_rain` = **0,533**, `macro_recall` = **0,854**.
- Recall `v1` khi chia sai theo khung (`leaky_split`): đêm mưa `night_rain` = **0,727**, độ thổi phồng `optimism_gap` = **+0,194** (+19,4 điểm %).
- Giải thích ngắn gọn vì sao điểm tổng (`overall`) và bản chia sai theo khung che khuất sự cố đêm mưa (đối chiếu `results/fig_cp1_slices.png`): Trên `honest_split`, `overall` = 0,873 trông khá ổn nhưng bị pha loãng bởi 360 mẫu `day_clear` (recall 0,95), còn `night_rain` thật chỉ đạt 0,533. Trên `leaky_split`, 216 cảnh bị trùng và 432/432 khung val (100%) nằm trong cảnh đã xuất hiện ở train, nên mô hình chỉ cần nhớ khung liền kề: `night_rain` nhảy lên 0,727 và `overall` = 0,949, che mất sự cố. Chỉ số theo lát cắt trong Hình `fig_cp1_slices.png` mới phơi bày khoảng cách thật giữa ca hiếm và ca phổ biến.

## 3. Phễu làm sạch dữ liệu AI sinh và cỡ mẫu hiệu dụng (CP2–CP3)

| Giai đoạn | Số mẫu còn lại / bị loại | Nhận xét từ `results/cp2_label_trust.json` & `cp3_curation.json` |
|---|---|---|
| Tổng mẫu `gen_pool` ban đầu | **640** | 640 mẫu đêm mưa do AI sinh có điều kiện. |
| Bị loại do ảo giác thiếu vật / lệch hộp / vật ma | **Bị loại 200 mẫu** (thiếu vật 66, lệch hộp 66, vật ma 68); **còn 440** | Precision mẫu sạch trên tập kiểm tay = **1,00** (45/45 mẫu được giữ đều sạch); `dirty_rejection_recall` = **1,00**. |
| Bị loại do rò rỉ tập kiểm định & trùng lặp | **Bị loại thêm 103 mẫu** (rò rỉ val 19, trùng lặp 84); **còn 337** | Sau đó chọn ngân sách 140 mẫu bất định nhất cho huấn luyện. |
| Cỡ mẫu hiệu dụng `ESS` khi oversample ×15 | **ESS = 215,27** | So với số lượt danh nghĩa = **852 lượt**; ESS chỉ ~25,3%, còn 852 mẫu mới độc lập có ESS = 852. Oversample không tạo thêm thông tin độc lập. |

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

- Tỷ lệ rớt tín hiệu cảm biến ước lượng từ log đêm mưa chưa gán nhãn `dropout_p` = **0,269** (26,9%), khoảng cách chuẩn L2 `mean_l2_gap` = **9,001**.
- Đối chiếu Recall đêm mưa và ban ngày của 4 cấu hình trong `results/cp4_sim_adapt.json` (`real_only`, `raw_sim`, `wide_dr`, `targeted_dr`): `real_only` NR = 0,533 / day = 0,950; `raw_sim` NR = 0,533 / day = 0,533 (tệ hơn cả real vì sim lệch thang đo và thiếu dropout); `wide_dr` NR = 0,683 / day = 0,944; `targeted_dr` NR = **0,950** / day = **0,950**. Targeted DR tăng **+41,7 điểm %** Recall đêm mưa so với `raw_sim`, vượt ngưỡng yêu cầu ≥ +25 điểm % và đạt ≥ 68 %. Nhiễu quá rộng (`wide_dr`, dropout 78 %, jitter ±340 %) chỉ cải thiện một phần vì làm biến dạng cả đặc trưng hữu ích.

## 5. Quyết định tỷ lệ trộn, hiệu chuẩn ngưỡng và bàn giao `det-v2` (CP5)

- Tỷ lệ trộn được chọn `α*` = **0,45**; các tỷ lệ bị loại do vi phạm ngưỡng bảo vệ `day_clear_f1` (`max_day_drop = 4,0 %`): **0,65 và 0,85** (F1 ban ngày tương ứng 0,9248 và 0,8398, thấp hơn mức sàn 0,9288).
- Ngưỡng quyết định tối ưu sau hiệu chuẩn `calibrated_threshold` = **0,50** (FPR ban ngày = **0,0444**), sai số hiệu chuẩn `ECE` = **0,0438**.
- So sánh ở cùng ngân sách huấn luyện trên tập kiểm định thật (`results/cp5_mixing.json`):
  - `v1` (`α = 0`): đêm mưa = **0,533**, F1 ban ngày = **0,9688**.
  - Trộn bừa chưa lọc (`α = 0,30`): đêm mưa = **0,533**, F1 ban ngày = **0,7725**.
  - `det-v2` đã lọc + Targeted DR tại `α*`: đêm mưa = **0,9833**, F1 ban ngày = **0,9526**.
- Vì sao đường chấm trên tập kiểm tra có lẫn ảnh sinh (`corrupted_synth_test_recall` trong `fig_cp5_mixing.png`) lại dẫn tới quyết định sai nếu dùng làm thước đo phát hành? Vì tập "test" đó trộn 80 % mẫu sinh + 20 % mẫu thật, nên recall tăng gần đơn điệu theo `α` (0,605 → 0,949) và thưởng cho việc học thuộc dữ liệu sinh. Nếu dùng nó làm thước đo phát hành sẽ chọn `α` cao (0,65–0,85) dù `day_clear` thật đã sụp (F1 còn 0,84–0,92) — đúng cái bẫy "test sinh" cần tránh.
- Bốn lỗi cài sẵn `B1`, `B2`, `B3`, `B4` đã tìm thấy ở đâu và gây hậu quả gì nếu không sửa? **B1** (`starter/audit.py::optimism_gap`) trả `honest - leaky` nên dấu bị ngược, che mất độ thổi phồng (sửa thành `leaky - honest`). **B2** (`starter/label_trust.py::box_area`) không chặn chiều rộng/cao âm nên hộp ngược cho diện tích dương, làm sai IoU và cổng "thiếu vật". **B3** (`starter/sim_adapt.py::channel_mean_std`) gộp toàn ma trận thành một scalar thay vì từng kênh, khiến chuẩn hoá/DR lệch và Targeted DR mất tác dụng. **B4** (`starter/mixing.py::expected_calibration_error`) lấy trung bình đều các bin thay vì trọng số `n_b/N`, làm ECE sai và đánh giá hiệu chuẩn không đáng tin.

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

- Đối chiếu 5 dự đoán ở mục 1 với kết quả sau khi chạy `python run.py all` (dự đoán nào đúng, nào lệch, và vì sao, dựa trên số đo từ dữ liệu `MSHV` của bạn): (1) **Đúng**: chia theo khung làm `night_rain` tăng từ 0,533 lên 0,727, `optimism_gap` = +19,4 điểm %. (2) **Đúng một phần**: trộn bừa `α = 0,30` không tăng Recall đêm mưa (vẫn 0,533) nhưng đúng là F1 ban ngày sụp còn 0,773 do nhãn ảo giác. (3) **Đúng**: oversample ×15 chỉ đạt ESS = 215,27 trên 852 lượt danh nghĩa, thấp hơn nhiều so với 852 mẫu mới độc lập. (4) **Đúng**: `targeted_dr` đạt NR 0,950 so với `wide_dr` 0,683 và `raw_sim` 0,533. (5) **Đúng**: ở `α = 0,85`, `day_clear_f1` tụt còn 0,840 trong khi `night_rain` = 1,0 — F1 ban ngày là chỉ số cảnh báo quên nhóm cũ.
- Đề xuất bước kiểm định tiếp theo ở Buổi 13 (Day 28) trước khi phát hành `det-v2`: chạy kiểm thử vòng kín trên log thật tách cảnh hoàn toàn (không dùng test sinh), theo dõi đồng thời `per_slice` (`night_rain`, `day_clear`), FPR ban ngày và ECE; kiểm tra phân bố ca hiếm mới và triển khai canary có ngưỡng rollback nếu `day_clear_f1` tụt quá 2,5 điểm % hoặc ECE > 0,06, rồi tái hiệu chuẩn ngưỡng trên dữ liệu vận hành trước khi phát hành.
