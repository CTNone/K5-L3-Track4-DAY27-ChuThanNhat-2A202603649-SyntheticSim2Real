"""ST1 · Tự động hiệu chỉnh ngưỡng Label Trust từ tập kiểm tay (audit_mask)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))

from lib.io import load_pack  # noqa: E402
from lib.model import train_detector_head  # noqa: E402
from starter import audit, curation, label_trust, mixing, sim_adapt  # noqa: E402

ALPHAS = (0.0, 0.10, 0.20, 0.30, 0.45, 0.65, 0.85)


def _sweep(R, G, S, keep, X_tr, y_tr, X_va, y_va, sl_va):
    final_keep, _ = curation.dedup_and_decontaminate(G["emb"], keep, X_va)
    clean_X, clean_y, _ = sim_adapt.sanitize_sim_pool(S["emb"], S["label"], max_abs=20.0)
    gap = sim_adapt.estimate_real_gap(clean_X, R["unlabeled_night_rain_emb"])
    sim_X = sim_adapt.apply_targeted_dr(clean_X, gap, seed=7)
    cur_X = np.vstack([G["emb"][final_keep], sim_X])
    cur_y = np.concatenate([G["label"][final_keep], clean_y])

    rows = []
    for alpha in ALPHAS:
        Xm, ym, wm = mixing.make_same_budget_mix(X_tr, y_tr, cur_X, cur_y, alpha)
        head = train_detector_head(Xm, ym, wm)
        sm = audit.slice_metrics(y_va, head.predict_proba(X_va), sl_va)
        rows.append({
            "alpha": alpha,
            "day_clear_f1": sm["per_slice"]["day_clear"]["f1"],
            "day_clear_recall": sm["per_slice"]["day_clear"]["recall"],
            "night_rain_recall": sm["per_slice"]["night_rain"]["recall"],
        })
    choice = mixing.select_mix_ratio(rows, max_day_drop=0.04)
    return choice, int(np.sum(final_keep))


def main() -> int:
    pack = load_pack(LAB / "data" / "my_data")
    R, G, S = pack.real, pack.gen, pack.sim
    hv = R["honest_val_mask"].astype(bool)
    X_tr, y_tr = R["emb"][~hv], R["label"][~hv]
    X_va, y_va, sl_va = R["emb"][hv], R["label"][hv], R["slice_id"][hv]

    audit_mask, audit_clean = G["audit_mask"], G["audit_is_clean"]
    best = None
    for min_iou in np.arange(0.50, 0.71, 0.05):
        for min_score in np.arange(0.45, 0.66, 0.05):
            keep, rep = label_trust.filter_label_trust(
                G, min_iou=float(min_iou), min_score=float(min_score), max_ghosts=0
            )
            q = label_trust.audit_filter_quality(keep, audit_mask, audit_clean)
            if q["clean_precision_kept"] >= 0.98:
                key = (rep["kept"], q["dirty_rejection_recall"])
                if best is None or key > best[0]:
                    best = (key, float(min_iou), float(min_score), rep, q)

    default_keep, default_rep = label_trust.filter_label_trust(G)
    default_q = label_trust.audit_filter_quality(default_keep, audit_mask, audit_clean)
    default_choice, default_curated = _sweep(
        R, G, S, default_keep, X_tr, y_tr, X_va, y_va, sl_va
    )

    print("ST1 · Hiệu chỉnh ngưỡng Label Trust từ 60 mẫu kiểm tay")
    print(f"Ngưỡng mặc định (0.60, 0.55): kept={default_rep['kept']}/640, "
          f"precision={default_q['clean_precision_kept']:.3f}, "
          f"dirty_rejection={default_q['dirty_rejection_recall']:.3f}, "
          f"curated={default_curated}, alpha*={default_choice['selected_alpha']:.2f}, "
          f"NR_recall={default_choice['selected_night_rain_recall']:.3f}")

    if best is None:
        print("Không tìm thấy ngưỡng nào đạt clean_precision_kept >= 0.98; giữ mặc định.")
        return 0

    _, min_iou, min_score, rep, q = best
    tuned_keep, _ = label_trust.filter_label_trust(
        G, min_iou=min_iou, min_score=min_score, max_ghosts=0
    )
    tuned_choice, tuned_curated = _sweep(
        R, G, S, tuned_keep, X_tr, y_tr, X_va, y_va, sl_va
    )
    print(f"Ngưỡng tối ưu ({min_iou:.2f}, {min_score:.2f}): kept={rep['kept']}/640, "
          f"precision={q['clean_precision_kept']:.3f}, "
          f"dirty_rejection={q['dirty_rejection_recall']:.3f}, "
          f"curated={tuned_curated}, alpha*={tuned_choice['selected_alpha']:.2f}, "
          f"NR_recall={tuned_choice['selected_night_rain_recall']:.3f}")
    delta = tuned_choice["selected_night_rain_recall"] - default_choice["selected_night_rain_recall"]
    print(f"Delta night_rain recall (tuned - default) = {delta:+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
