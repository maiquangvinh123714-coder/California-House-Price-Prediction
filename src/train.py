"""Huấn luyện, tối ưu siêu tham số (Optuna), khoảng dự đoán, SHAP, lưu model.

Chạy:  python -m src.train            (nhanh, dùng tham số mặc định đã chọn)
       python -m src.train --tune 30  (tối ưu bằng Optuna, 30 lần thử)
"""
import argparse
import json
import warnings
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.data import ROOT, TARGET, load_data
from src.features import FeatureEngineer, build_preprocessor

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
SEED = 42
MODELS_DIR, REPORTS_DIR = ROOT / "models", ROOT / "reports"
DEFAULT_XGB = dict(n_estimators=600, learning_rate=0.05, max_depth=6, subsample=0.8,
                   colsample_bytree=0.8, min_child_weight=3, reg_lambda=1.0)


def make_model(reg) -> TransformedTargetRegressor:
    """Pipeline + dự đoán log(giá) để giảm lệch phải, rồi đổi ngược về $."""
    pipe = Pipeline([("fe", FeatureEngineer(random_state=SEED)), ("prep", build_preprocessor()),
                     ("reg", reg)])
    return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)


def xgb(params):
    return XGBRegressor(**params, random_state=SEED, n_jobs=-1, tree_method="hist")


def metrics(y_true, y_pred):
    return {"rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "mae": float(mean_absolute_error(y_true, y_pred)),
            "r2": float(r2_score(y_true, y_pred)),
            "mape": float(np.mean(np.abs(y_true - y_pred) / y_true))}


def tune_xgb(X, y, n_trials):
    kf = KFold(3, shuffle=True, random_state=SEED)

    def objective(t):
        p = dict(n_estimators=t.suggest_int("n_estimators", 300, 1000, step=100),
                 learning_rate=t.suggest_float("learning_rate", 0.02, 0.15, log=True),
                 max_depth=t.suggest_int("max_depth", 3, 9),
                 subsample=t.suggest_float("subsample", 0.6, 1.0),
                 colsample_bytree=t.suggest_float("colsample_bytree", 0.5, 1.0),
                 min_child_weight=t.suggest_int("min_child_weight", 1, 10),
                 reg_lambda=t.suggest_float("reg_lambda", 0.1, 10, log=True))
        return cross_val_score(make_model(xgb(p)), X, y, cv=kf,
                               scoring="neg_root_mean_squared_error").mean()

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials)
    print(f"Optuna best CV RMSE = {-study.best_value:,.0f}")
    return study.best_params


def main(n_trials: int):
    MODELS_DIR.mkdir(exist_ok=True); REPORTS_DIR.mkdir(exist_ok=True)
    df = load_data()
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    print(f"Dữ liệu sau làm sạch: {len(df)} dòng | giá trung vị = ${y.median():,.0f}")
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED)

    params = tune_xgb(X_tr, y_tr, n_trials) if n_trials > 0 else DEFAULT_XGB
    candidates = {
        "Baseline (trung vị)": DummyRegressor(strategy="median"),
        "Ridge": Ridge(alpha=1.0),
        "RandomForest": RandomForestRegressor(n_estimators=200, min_samples_leaf=2, n_jobs=-1,
                                              random_state=SEED),
        "XGBoost": xgb(params),
    }
    kf = KFold(5, shuffle=True, random_state=SEED)
    results, fitted = [], {}
    for name, reg in candidates.items():
        m = make_model(reg)
        cv_rmse = -cross_val_score(m, X_tr, y_tr, cv=kf, scoring="neg_root_mean_squared_error").mean()
        m.fit(X_tr, y_tr)
        r = {"model": name, "cv_rmse": float(cv_rmse), **metrics(y_te, m.predict(X_te))}
        results.append(r); fitted[name] = m
        print(f"{name:20s} CV RMSE={cv_rmse:9,.0f} | test RMSE={r['rmse']:9,.0f} "
              f"MAE={r['mae']:9,.0f} R2={r['r2']:.3f} MAPE={r['mape']:.1%}")

    best = min((r for r in results), key=lambda r: r["cv_rmse"])["model"]   # chọn theo CV, không theo test
    model = fitted[best]
    pred = model.predict(X_te)
    print(f"\nModel chọn: {best}")

    # ---- Khoảng dự đoán 90% bằng residual out-of-fold (log-scale) ----
    oof = cross_val_predict(make_model(candidates[best]), X_tr, y_tr, cv=kf)
    log_res = np.abs(np.log1p(y_tr.values) - np.log1p(oof))
    q = float(np.quantile(log_res, 0.90))
    lo, hi = pred * np.exp(-q), pred * np.exp(q)
    coverage = float(np.mean((y_te.values >= lo) & (y_te.values <= hi)))
    print(f"Khoảng dự đoán 90%: nhân/chia {np.exp(q):.2f}x | độ phủ thực tế trên test = {coverage:.1%}")

    # ---- Biểu đồ ----
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].scatter(y_te, pred, s=6, alpha=.35); mx = y_te.max()
    ax[0].plot([0, mx], [0, mx], "r--"); ax[0].set_xlabel("Giá thật ($)"); ax[0].set_ylabel("Giá dự đoán ($)")
    ax[0].set_title(f"{best}: thật vs dự đoán")
    ax[1].hist(y_te - pred, bins=60); ax[1].set_title("Phân phối sai số (thật - dự đoán)")
    fig.savefig(REPORTS_DIR / "pred_vs_actual.png", dpi=120, bbox_inches="tight"); plt.close(fig)

    # ---- Sai số theo phân khúc giá ----
    seg = pd.cut(y_te, [0, 150_000, 250_000, 350_000, 500_000], labels=["<150k", "150-250k", "250-350k", ">350k"])
    seg_mape = (np.abs(y_te - pred) / y_te).groupby(seg, observed=True).mean()
    print("MAPE theo phân khúc giá:", {k: f"{v:.1%}" for k, v in seg_mape.items()})

    # ---- SHAP ----
    top = {}
    try:
        import shap
        fitted_pipe = model.regressor_
        Xt = fitted_pipe.named_steps["prep"].transform(fitted_pipe.named_steps["fe"].transform(X_te))
        names = fitted_pipe.named_steps["prep"].get_feature_names_out()
        sv = shap.TreeExplainer(fitted_pipe.named_steps["reg"]).shap_values(Xt)
        shap.summary_plot(sv, Xt, feature_names=names, show=False, max_display=15)
        plt.savefig(REPORTS_DIR / "shap_summary.png", dpi=120, bbox_inches="tight"); plt.close()
        top = pd.Series(np.abs(sv).mean(0), index=names).sort_values(ascending=False).head(8)
        print("Top yếu tố ảnh hưởng (mean |SHAP|, log-giá):\n", top.round(3).to_string())
        top = top.round(4).to_dict()
    except Exception as e:
        print("Bỏ qua SHAP:", e)

    joblib.dump(model, MODELS_DIR / "house_model.joblib")
    (MODELS_DIR / "metrics.json").write_text(json.dumps({
        "best_model": best, "xgb_params": params, "interval_log_q90": q,
        "interval_coverage_test": coverage, "all_models": results,
        "mape_by_segment": {str(k): float(v) for k, v in seg_mape.items()},
        "top_shap": top}, indent=2, default=float))
    print("\nĐã lưu: models/house_model.joblib, models/metrics.json, reports/*.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--tune", type=int, default=0)
    main(ap.parse_args().tune)
