"""Build the CSV files submitted with the report from results/ (M2 runs) and results/baseline_m0/ (M0 RQ runs).

  python scripts/make_submission_csv.py                 # -> results/submission/

Outputs (UTF-8 with BOM so Excel opens Korean headers correctly)
  01_모델별_구간_예측.csv   window-level probability and prediction for every model / condition / RQ
  02_참가자별_점수.csv       participant Macro-F1 for every row group of 01
  03_융합_성능_차이.csv      common experiment: fusion minus EDA / BVP per participant (M0, M1, M2)
  04_조건별_오류표.csv       Baseline FP, Amusement FP, Stress miss with denominators for every row group of 01
  05_RQ1_오류중복.csv        RQ1: per-participant EDA/BVP error overlap (Jaccard) and fusion gains (M2, M0)
  06_구간_채택_제외.csv      windows kept per condition and excluded per reason, per participant
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.eval.metrics import macro_f1
from src.utils import common_parser, config_from_args, resolve

KEY = ["실험", "모델", "조건", "seed"]
EXP_ORDER = ["공통", "RQ2_strong", "RQ2_weak", "RQ3", "RQ4"]


def rows(exp, model, cond, seed, frame, prob, weight=None, thr=0.5):
    return pd.DataFrame({
        "실험": exp, "모델": model, "조건": cond, "seed": seed,
        "참가자": frame.subject.values, "구간_ID": frame.window_id.values,
        "원래_라벨": frame.orig_label.values, "정답": frame.y_true.values,
        "스트레스_확률": np.asarray(prob), "예측": (np.asarray(prob) >= thr).astype(int),
        "EDA_선택가중치": np.nan if weight is None else np.asarray(weight),
    })


def window_predictions(res: Path, m0_res: Path, thr: float) -> pd.DataFrame:
    out = []
    for m in ("m0", "m1", "m2"):
        d = pd.read_csv(res / "predictions" / f"{m}_seed42.csv")
        for cond, g in d.groupby("condition"):
            out.append(rows("공통", m, cond, "42", g, g.prob, thr=thr))
    for m, base in (("m0", m0_res), ("m2", res)):
        d = pd.read_csv(base / "predictions" / f"rq2_{m}_seed42.csv")
        d = d[(d.noise_level != "clean") & (d.condition != "eda")]
        for (lv, cond), g in d.groupby(["noise_level", "condition"]):
            out.append(rows(f"RQ2_{lv}", m, cond, "42", g, g.prob, thr=thr))
        d = pd.read_csv(base / "predictions" / f"rq3_{m}_seed42.csv")
        out.append(rows("RQ3", m, "prediction_fusion_wstar", "42", d, d.p_wstar, d.w_star, thr))
        d = pd.read_csv(base / "predictions" / f"rq4_members_{m}.csv")
        s2 = "43_boot" if bool(d.bootstrap_2.iloc[0]) else "43"
        for cond, seed, p in (("eda_2", s2, d.eda_2), ("bvp_2", s2, d.bvp_2),
                              ("eda+eda", f"42+{s2}", (d.eda_1 + d.eda_2) / 2),
                              ("bvp+bvp", f"42+{s2}", (d.bvp_1 + d.bvp_2) / 2),
                              ("eda+bvp_2", f"42+{s2}", (d.eda_1 + d.bvp_2) / 2),
                              ("eda_2+bvp", f"42+{s2}", (d.eda_2 + d.bvp_1) / 2)):
            out.append(rows("RQ4", m, cond, seed, d, p, thr=thr))
    p = pd.concat(out, ignore_index=True)
    p["_e"] = p.실험.map(EXP_ORDER.index)
    p["_s"] = p.참가자.str.lstrip("S").astype(int)
    return p.sort_values(["_e", "모델", "조건", "_s", "구간_ID"]).drop(columns=["_e", "_s"]).reset_index(drop=True)


def participant_scores(p: pd.DataFrame) -> pd.DataFrame:
    s = (p.groupby(KEY + ["참가자"], sort=False)
          .apply(lambda g: pd.Series({"구간수": len(g), "Macro_F1": macro_f1(g.정답, g.예측)}), include_groups=False)
          .reset_index())
    s["구간수"] = s.구간수.astype(int)
    return s


def error_table(p: pd.DataFrame) -> pd.DataFrame:
    def counts(g):
        out = {}
        for code, name, wrong in ((1, "Baseline_오탐", 1), (3, "Amusement_오탐", 1), (2, "Stress_누락", 0)):
            sel = g.원래_라벨 == code
            n, N = int((g.예측[sel] == wrong).sum()), int(sel.sum())
            out[f"{name}_건수"], out[f"{name}_분모"], out[f"{name}_퍼센트"] = n, N, 100.0 * n / N
        return pd.Series(out)
    e = p.groupby(KEY, sort=False).apply(counts, include_groups=False).reset_index()
    ints = [c for c in e.columns if c.endswith(("_건수", "_분모"))]
    e[ints] = e[ints].astype(int)
    return e.round(6)


def fusion_diff(s: pd.DataFrame) -> pd.DataFrame:
    c = s[s.실험 == "공통"].pivot_table(index=["모델", "참가자"], columns="조건", values="Macro_F1")
    out = pd.DataFrame({
        "특징융합_minus_EDA": c.feature_fusion - c.eda, "특징융합_minus_BVP": c.feature_fusion - c.bvp,
        "예측융합_minus_EDA": c.prediction_fusion - c.eda, "예측융합_minus_BVP": c.prediction_fusion - c.bvp,
    }).reset_index()
    out["_s"] = out.참가자.str.lstrip("S").astype(int)
    return out.sort_values(["모델", "_s"]).drop(columns="_s")


def rq1_overlap(res: Path, m0_res: Path) -> pd.DataFrame:
    out = []
    for m, base in (("m2", res), ("m0", m0_res)):
        t = pd.read_csv(base / "scores" / "rq1_per_subject.csv")
        out.append(pd.DataFrame({
            "모델": m, "참가자": t.subject, "EDA_오류수": t.eda_errors, "BVP_오류수": t.bvp_errors,
            "둘다_오류수": t.both_errors, "하나이상_오류수": t.either_errors, "오류중복_Jaccard": t.error_overlap,
            "특징융합_minus_EDA": t.feature_fusion - t.eda, "특징융합_minus_BVP": t.feature_fusion - t.bvp,
            "예측융합_minus_EDA": t.prediction_fusion - t.eda, "예측융합_minus_BVP": t.prediction_fusion - t.bvp,
        }))
    return pd.concat(out, ignore_index=True)


def window_summary(res: Path) -> pd.DataFrame:
    w = pd.read_csv(res / "windows" / "window_summary.csv")
    out = pd.DataFrame({
        "참가자": w.subject, "채택_Baseline": w.baseline, "채택_Stress": w.stress, "채택_Amusement": w.amusement,
        "제외_조건전환": w.label_transition, "제외_라벨0": w.other_label_0, "제외_라벨4": w.other_label_4,
        "제외_끝부분부족": w.incomplete_tail,
    })
    out.insert(4, "채택_합계", out[["채택_Baseline", "채택_Stress", "채택_Amusement"]].sum(axis=1))
    out["후보_합계"] = out.채택_합계 + out[[c for c in out.columns if c.startswith("제외_")]].sum(axis=1)
    return out


def main():
    p = common_parser(__doc__)
    p.add_argument("--out", default="results/submission")
    args = p.parse_args()
    cfg = config_from_args(args)
    res = resolve(cfg["paths"]["results_dir"])
    m0_res = res / "baseline_m0"
    out = resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)

    pred = window_predictions(res, m0_res, cfg["evaluation"]["threshold"])
    scores = participant_scores(pred)
    files = {
        "01_모델별_구간_예측.csv": pred,
        "02_참가자별_점수.csv": scores.round(6),
        "03_융합_성능_차이.csv": fusion_diff(scores).round(6),
        "04_조건별_오류표.csv": error_table(pred),
        "05_RQ1_오류중복.csv": rq1_overlap(res, m0_res).round(6),
        "06_구간_채택_제외.csv": window_summary(res),
    }
    for name, df in files.items():
        df.to_csv(out / name, index=False, encoding="utf-8-sig", lineterminator="\r\n")
        print(f"{name}: {len(df)} rows")


if __name__ == "__main__":
    main()
