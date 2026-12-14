"""ST2 · Hard-example curation: giữ 50% mẫu tổng hợp gần biên quyết định nhất."""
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


def _curve(R, G, S, synth_X, synth_y, X_tr, y_tr, X_va, y_va, sl_va):
    rows = []
    for alpha in ALPHAS:
        Xm, ym, wm = mixing.make_same_budget_mix(X_tr, y_tr, synth_X, synth_y, alpha)
        head = train_detector_head(Xm, ym, wm)
        sm = audit.slice_metrics(y_va, head.predict_proba(X_va), sl_va)
        rows.append((
            alpha,
            sm["per_slice"]["night_rain"]["recall"],
            sm["per_slice"]["day_clear"]["f1"],
        ))
    return rows


def main() -> int:
    pack = load_pack(LAB / "data" / "my_data")
    R, G, S = pack.real, pack.gen, pack.sim
    hv = R["honest_val_mask"].astype(bool)
    X_tr, y_tr = R["emb"][~hv], R["label"][~hv]
    X_va, y_va, sl_va = R["emb"][hv], R["label"][hv], R["slice_id"][hv]

    keep, _ = label_trust.filter_label_trust(G)
    final_keep, _ = curation.dedup_and_decontaminate(G["emb"], keep, X_va)
    clean_X, clean_y, _ = sim_adapt.sanitize_sim_pool(S["emb"], S["label"], max_abs=20.0)
    gap = sim_adapt.estimate_real_gap(clean_X, R["unlabeled_night_rain_emb"])
    sim_X = sim_adapt.apply_targeted_dr(clean_X, gap, seed=7)

    cur_X = np.vstack([G["emb"][final_keep], sim_X])
    cur_y = np.concatenate([G["label"][final_keep], clean_y])

    v1 = train_detector_head(X_tr, y_tr)
    probs = v1.predict_proba(cur_X)
    n = len(cur_X)
    half = max(1, int(round(0.5 * n)))

    hard_idx = np.argsort(np.abs(probs - 0.5), kind="stable")[:half]
    rng = np.random.default_rng(202603649)
    rand_idx = rng.permutation(n)[:half]

    print("ST2 · Hard-example curation (giữ 50% mẫu tổng hợp, cùng ngân sách)")
    print(f"Tổng synth đã làm sạch: {n} mẫu; mỗi nhánh giữ {half} mẫu")
    print(f"{'alpha':>6} | {'random NR':>9} {'random DC-F1':>12} | "
          f"{'hard NR':>8} {'hard DC-F1':>10}")

    rand_curve = _curve(R, G, S, cur_X[rand_idx], cur_y[rand_idx], X_tr, y_tr, X_va, y_va, sl_va)
    hard_curve = _curve(R, G, S, cur_X[hard_idx], cur_y[hard_idx], X_tr, y_tr, X_va, y_va, sl_va)
    for (a, r_nr, r_dc), (_, h_nr, h_dc) in zip(rand_curve, hard_curve):
        print(f"{a:6.2f} | {r_nr:9.3f} {r_dc:12.3f} | {h_nr:8.3f} {h_dc:10.3f}")

    rand_best = max(rand_curve, key=lambda row: row[1])
    hard_best = max(hard_curve, key=lambda row: row[1])
    print(f"Đỉnh night_rain: random={rand_best[1]:.3f} (alpha={rand_best[0]:.2f}), "
          f"hard={hard_best[1]:.3f} (alpha={hard_best[0]:.2f}), "
          f"delta={hard_best[1] - rand_best[1]:+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
