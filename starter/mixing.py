"""CP5 · Trộn dữ liệu cùng ngân sách, ràng buộc bảo vệ F1, hiệu chuẩn ngưỡng và kiểm tra ECE."""
from __future__ import annotations

import numpy as np


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Tính sai số hiệu chuẩn kỳ vọng ECE (Expected Calibration Error — nối Buổi 05 & 09).

    Chia đoạn [0, 1] thành `n_bins` khoảng đều nhau. Với mỗi khoảng b có `n_b > 0` mẫu:
        `ECE = sum_b (n_b / N) * |acc(b) - conf(b)|`
    trong đó `acc(b)` là tỷ lệ nhãn thật y=1 trong khoảng b, `conf(b)` là xác suất dự đoán trung bình trong khoảng b.
    Lưu ý: phải nhân trọng số `n_b / N` cho từng khoảng, KHÔNG lấy trung bình cộng đều qua các khoảng!
    """
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.clip(np.asarray(y_prob, dtype=float).ravel(), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        n_b = int(np.sum(m))
        if n_b > 0:
            ece += (n_b / n) * abs(float(np.mean(y[m])) - float(np.mean(p[m])))
    return float(ece)


def make_same_budget_mix(
    real_X: np.ndarray,
    real_y: np.ndarray,
    synth_X: np.ndarray,
    synth_y: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo tập huấn luyện hỗn hợp có TỔNG TRỌNG SỐ cố định bằng đúng `B = len(real_y)`.

    Quy tắc (Slide 76 & 80 — so sánh cùng ngân sách cập nhật):
        - `alpha` phải nằm trong [0.0, 0.95] (ném `ValueError` nếu nằm ngoài đoạn).
        - Nếu `alpha <= 0.0` hoặc `len(synth_y) == 0`:
          trả về `(real_X.copy(), real_y.copy(), np.ones(len(real_y), dtype=float))`.
        - Nếu `alpha > 0.0` và `len(synth_y) > 0`:
          ghép nối `[real_X, synth_X]` và `[real_y, synth_y]` với trọng số sao cho tổng trọng số thật bằng
          `(1 - alpha) * B` và tổng trọng số tổng hợp bằng `alpha * B` (phân đều trong mỗi nguồn).
    """
    alpha = float(alpha)
    if not (0.0 <= alpha <= 0.95):
        raise ValueError("alpha phải nằm trong [0.0, 0.95]")

    real_X = np.asarray(real_X, dtype=float)
    real_y = np.asarray(real_y).ravel()
    synth_X = np.asarray(synth_X, dtype=float)
    synth_y = np.asarray(synth_y).ravel()
    budget = float(len(real_y))

    if alpha <= 0.0 or len(synth_y) == 0:
        return real_X.copy(), real_y.copy(), np.ones(len(real_y), dtype=float)

    X = np.vstack([real_X, synth_X])
    y = np.concatenate([real_y, synth_y])
    w_real = np.full(len(real_y), (1.0 - alpha) * budget / len(real_y), dtype=float)
    w_synth = np.full(len(synth_y), alpha * budget / len(synth_y), dtype=float)
    w = np.concatenate([w_real, w_synth])
    return X, y, w


def select_mix_ratio(sweep_rows: list[dict], max_day_drop: float = 0.02) -> dict:
    """Chọn tỷ lệ trộn `alpha` tối ưu trên tập kiểm định thật với ràng buộc bảo vệ cả F1 lẫn Recall ban ngày.

    Mỗi phần tử trong `sweep_rows` là một dict có:
        `{"alpha": float, "day_clear_f1": float, "day_clear_recall": float, "night_rain_recall": float}`.
    (Nếu bản ghi không có `day_clear_f1`, dùng `day_clear_recall` làm chỉ số bảo vệ thay thế.)

    Quy tắc:
        1. Dòng gốc (baseline) là dòng có `alpha` nhỏ nhất (thường là `0.0`).
        2. Ngưỡng bảo vệ ban ngày: chỉ số bảo vệ `guard = day_clear_f1` không được tụt quá `max_day_drop`
           so với dòng gốc (`guard + 1e-12 >= base_guard - max_day_drop`), VÀ `day_clear_recall` cũng không tụt quá `max_day_drop`.
        3. Trong các dòng hợp lệ (`eligible`), chọn dòng có `night_rain_recall` lớn nhất; nếu hoà (chênh <= 1e-9),
           ưu tiên `alpha` nhỏ hơn.

    Trả về dict gồm:
        `selected_alpha`, `baseline_day_clear_f1`, `min_allowed_day_clear_f1`,
        `selected_night_rain_recall`, `selected_day_clear_f1`, `selected_day_clear_recall`,
        `eligible_alphas`, `rejected_alphas`.
    """
    rows = list(sweep_rows)
    if not rows:
        return {
            "selected_alpha": 0.0,
            "baseline_day_clear_f1": 0.0,
            "min_allowed_day_clear_f1": -float(max_day_drop),
            "selected_night_rain_recall": 0.0,
            "selected_day_clear_f1": 0.0,
            "selected_day_clear_recall": 0.0,
            "eligible_alphas": [],
            "rejected_alphas": [],
        }

    baseline = min(rows, key=lambda r: float(r["alpha"]))
    base_guard = float(baseline.get("day_clear_f1", baseline["day_clear_recall"]))
    base_recall = float(baseline["day_clear_recall"])
    min_allowed = base_guard - float(max_day_drop)

    eligible: list[dict] = []
    rejected: list[float] = []
    for r in rows:
        guard = float(r.get("day_clear_f1", r["day_clear_recall"]))
        day_recall = float(r["day_clear_recall"])
        if guard + 1e-12 >= min_allowed and day_recall + 1e-12 >= base_recall - float(max_day_drop):
            eligible.append(r)
        else:
            rejected.append(float(r["alpha"]))

    if not eligible:
        eligible = [baseline]

    best = eligible[0]
    for r in eligible[1:]:
        r_recall = float(r["night_rain_recall"])
        b_recall = float(best["night_rain_recall"])
        if r_recall > b_recall + 1e-9:
            best = r
        elif abs(r_recall - b_recall) <= 1e-9 and float(r["alpha"]) < float(best["alpha"]):
            best = r

    return {
        "selected_alpha": float(best["alpha"]),
        "baseline_day_clear_f1": base_guard,
        "min_allowed_day_clear_f1": float(min_allowed),
        "selected_night_rain_recall": float(best["night_rain_recall"]),
        "selected_day_clear_f1": float(best.get("day_clear_f1", best["day_clear_recall"])),
        "selected_day_clear_recall": float(best["day_clear_recall"]),
        "eligible_alphas": [float(r["alpha"]) for r in eligible],
        "rejected_alphas": rejected,
    }


def calibrate_decision_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    slice_ids: np.ndarray,
    max_day_fpr: float = 0.05,
) -> dict:
    """Tìm ngưỡng quyết định `threshold*` trong lưới [0.15, 0.85] (bước 0.05, tức 15 mốc) trên tập kiểm định thật.

    Mục tiêu: tối đa hoá F1 trên lát cắt `night_rain` (mã 3) với ràng buộc tỷ lệ báo động giả ban ngày
    (`FPR = FP / (FP + TN)` trên `day_clear`, mã 0) phải `<= max_day_fpr`.
    Nếu không ngưỡng nào thoả `max_day_fpr`, chọn ngưỡng có `day_clear_fpr` nhỏ nhất.
    Khi hoà F1 đêm mưa (chênh <= 1e-9), ưu tiên ngưỡng gần `0.50` hơn.

    Trả về dict: `{"threshold": float, "night_rain_f1": float, "night_rain_recall": float, "day_clear_fpr": float}`.
    """
    y = np.asarray(y_true).ravel().astype(int)
    p = np.asarray(y_prob, dtype=float).ravel()
    slices = np.asarray(slice_ids).ravel().astype(int)
    day = slices == 0
    night = slices == 3

    def _f1(mask: np.ndarray, pred: np.ndarray) -> tuple[float, float]:
        yt = y[mask]
        pr = pred[mask]
        tp = int(np.sum((yt == 1) & (pr == 1)))
        fp = int(np.sum((yt == 0) & (pr == 1)))
        fn = int(np.sum((yt == 1) & (pr == 0)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        return float(f1), float(rec)

    def _day_fpr(pred: np.ndarray) -> float:
        yt = y[day]
        pr = pred[day]
        fp = int(np.sum((yt == 0) & (pr == 1)))
        tn = int(np.sum((yt == 0) & (pr == 0)))
        return float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    grid = [round(0.15 + 0.05 * i, 2) for i in range(15)]
    scored = []
    for th in grid:
        pred = (p >= th).astype(int)
        nr_f1, nr_recall = _f1(night, pred)
        fpr = _day_fpr(pred)
        scored.append((th, nr_f1, nr_recall, fpr))

    eligible = [row for row in scored if row[3] <= max_day_fpr]
    if eligible:
        best = eligible[0]
        for row in eligible[1:]:
            if row[1] > best[1] + 1e-9:
                best = row
            elif abs(row[1] - best[1]) <= 1e-9 and abs(row[0] - 0.5) < abs(best[0] - 0.5):
                best = row
    else:
        best = scored[0]
        for row in scored[1:]:
            if row[3] < best[3] - 1e-9:
                best = row
            elif abs(row[3] - best[3]) <= 1e-9 and abs(row[0] - 0.5) < abs(best[0] - 0.5):
                best = row

    return {
        "threshold": float(best[0]),
        "night_rain_f1": float(best[1]),
        "night_rain_recall": float(best[2]),
        "day_clear_fpr": float(best[3]),
    }


def build_v2_recipe(
    real_train_X: np.ndarray,
    real_train_y: np.ndarray,
    real_train_slices: np.ndarray,
    real_val_X: np.ndarray,
    real_val_y: np.ndarray,
    real_val_slices: np.ndarray,
    real_unlabeled_nr: np.ndarray,
    gen_pack: dict,
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
) -> dict:
    """[THỬ THÁCH MỞ · CHẤM BẰNG GÓI RELEASE CUỐI BUỔI] Tự thiết kế trọn gói công thức huấn luyện `det-v2`.

    Bối cảnh thực chiến (không cho sẵn công thức hay tham số cứng):
        Cuối buổi, giảng viên sẽ phát hành gói dữ liệu ẩn (`t4d27-final-eval-pack.zip`) trên GitHub Releases
        chứa các tình huống vận hành khắc nghiệt hơn nhiều so với dữ liệu mẫu (có thể gặp tỷ lệ nhiễu nhãn
        ảo giác cao hơn, dữ liệu sim hỏng nặng hơn, lệch lớp cực đoan, độ rớt cảm biến cao hoặc nhóm ban ngày
        rất nhạy với báo động giả).

    Nhiệm vụ:
        Từ dữ liệu đầu vào (được phép dùng mọi hàm đã viết ở `starter/` và `lib.model.train_detector_head`),
        hãy tự thiết kế chiến lược làm sạch, cân bằng, thích nghi miền, trộn dữ liệu và hiệu chuẩn ngưỡng
        để trả về một bộ tham số mô hình tổng quát tốt trên tập kiểm tra ẩn chưa biết trước:
            `{"w": np.ndarray (D,), "b": float, "threshold": float}`

    Tiêu chí chấm phân bậc liên tục trên gói Release cuối buổi:
        - Tối đa hoá `night_rain` F1 trên tập kiểm tra ẩn,
        - Bảo vệ `day_clear` F1 không tụt quá ngưỡng,
        - Giữ sai số hiệu chuẩn `ECE` thấp (không đoán quá tự tin sai lệch).
    """
    from lib.model import train_detector_head
    from starter import audit, curation, label_trust, sim_adapt

    real_train_X = np.asarray(real_train_X, dtype=float)
    real_train_y = np.asarray(real_train_y).ravel().astype(int)
    real_val_X = np.asarray(real_val_X, dtype=float)
    real_val_y = np.asarray(real_val_y).ravel().astype(int)
    real_val_slices = np.asarray(real_val_slices).ravel().astype(int)
    real_unlabeled_nr = np.asarray(real_unlabeled_nr, dtype=float)
    sim_embs = np.asarray(sim_embs, dtype=float)
    sim_labels = np.asarray(sim_labels).ravel().astype(int)

    gen_emb = np.asarray(gen_pack["emb"], dtype=float)
    gen_y = np.asarray(gen_pack["label"]).ravel().astype(int)

    min_iou, min_score = 0.60, 0.55
    audit_mask = gen_pack.get("audit_mask")
    audit_clean = gen_pack.get("audit_is_clean")
    if audit_mask is not None and audit_clean is not None:
        audit_mask = np.asarray(audit_mask, dtype=bool).ravel()
        if int(np.sum(audit_mask)) >= 20:
            best_thr: tuple[int, float, float] | None = None
            for mi in (0.50, 0.55, 0.60, 0.65, 0.70):
                for ms in (0.45, 0.50, 0.55, 0.60, 0.65):
                    km, _ = label_trust.filter_label_trust(
                        gen_pack, min_iou=mi, min_score=ms, max_ghosts=0
                    )
                    q = label_trust.audit_filter_quality(km, audit_mask, audit_clean)
                    kept = int(np.sum(km))
                    if q["clean_precision_kept"] >= 0.98 and q["dirty_rejection_recall"] >= 0.90:
                        if best_thr is None or kept > best_thr[0]:
                            best_thr = (kept, mi, ms)
            if best_thr is not None:
                _, min_iou, min_score = best_thr

    keep, _ = label_trust.filter_label_trust(
        gen_pack, min_iou=min_iou, min_score=min_score, max_ghosts=0
    )
    keep, _ = curation.dedup_and_decontaminate(
        gen_emb, keep, real_val_X, dup_thresh=0.95, leak_thresh=0.95
    )
    gen_X, gen_y = gen_emb[keep], gen_y[keep]

    clean_sim_X, clean_sim_y, _ = sim_adapt.sanitize_sim_pool(sim_embs, sim_labels, max_abs=20.0)
    if len(clean_sim_X) > 0:
        gap_stats = sim_adapt.estimate_real_gap(clean_sim_X, real_unlabeled_nr)
        sim_X = sim_adapt.apply_targeted_dr(clean_sim_X, gap_stats, seed=7)
        sim_y = clean_sim_y
    else:
        sim_X, sim_y = clean_sim_X, clean_sim_y

    if len(sim_y) > 0 and len(gen_y) > 0:
        synth_X = np.vstack([gen_X, sim_X])
        synth_y = np.concatenate([gen_y, sim_y])
    elif len(gen_y) > 0:
        synth_X, synth_y = gen_X, gen_y
    elif len(sim_y) > 0:
        synth_X, synth_y = sim_X, sim_y
    else:
        synth_X = np.empty((0, real_train_X.shape[1]), dtype=float)
        synth_y = np.empty(0, dtype=int)

    if len(synth_y) == 0:
        head = train_detector_head(real_train_X, real_train_y)
        return {"w": head.w, "b": float(head.b), "threshold": 0.5}

    alphas = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.65, 0.85)
    rows: list[dict] = []
    heads: dict[float, object] = {}
    for a in alphas:
        Xm, ym, wm = make_same_budget_mix(real_train_X, real_train_y, synth_X, synth_y, a)
        head = train_detector_head(Xm, ym, wm)
        heads[float(a)] = head
        sm = audit.slice_metrics(real_val_y, head.predict_proba(real_val_X), real_val_slices)
        rows.append({
            "alpha": float(a),
            "day_clear_f1": float(sm["per_slice"]["day_clear"]["f1"]),
            "day_clear_recall": float(sm["per_slice"]["day_clear"]["recall"]),
            "night_rain_recall": float(sm["per_slice"]["night_rain"]["recall"]),
        })

    choice = select_mix_ratio(rows, max_day_drop=0.02)
    best_alpha = float(choice["selected_alpha"])
    best_head = heads.get(best_alpha, heads[alphas[0]])

    val_probs = best_head.predict_proba(real_val_X)
    cal = calibrate_decision_threshold(real_val_y, val_probs, real_val_slices, max_day_fpr=0.05)
    return {
        "w": np.asarray(best_head.w, dtype=float).copy(),
        "b": float(best_head.b),
        "threshold": float(cal["threshold"]),
    }
