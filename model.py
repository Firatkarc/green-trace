"""GREEN TRACE: Naive Bayes vs. Logistic Regression (2025 Türkiye Şebeke Verisi)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "green_trace_2025.csv"
FIGURES_DIR = ROOT / "reports" / "figures"

FEATURE_COLS = [
    "total_solar_mwh", "wind", "hydro_mwh", "consumption_mwh",
    "solar_irradiance", "wind_speed_50m", "turkey_avg_temp_c",
    "hour_sin", "hour_cos", "month_sin", "month_cos",
]
CLASS_4_LABELS = ["Çok Temiz", "Temiz", "Kirli", "Çok Kirli"]


def _make_naive_bayes() -> GaussianNB:
    """Açık ve sabit parametrelerle Gaussian Naive Bayes modeli oluşturur."""
    return GaussianNB(var_smoothing=1e-9)


def _make_logreg() -> Pipeline:
    """Önce veriyi ölçekleyen, ardından Logistic Regression eğiten Pipeline oluşturur."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(solver="lbfgs", alpha=1.0, max_iter=1000, random_state=42)),
    ])


def _evaluate(task_name: str, model_name: str, model, X_all, y_all, X_te, y_te, cv, is_bin: bool) -> dict:
    """Bir modelin test doğruluğunu, F1 skorunu, ROC-AUC değerini ve 5-katlı CV sonucunu hesaplar."""
    pred = model.predict(X_te)
    acc = float(accuracy_score(y_te, pred))
    cv_acc = float(cross_val_score(model, X_all, y_all, cv=cv, scoring="accuracy").mean())
    auc = float(roc_auc_score(y_te, model.predict_proba(X_te)[:, 1])) if is_bin else None

    return {
        "Görev": task_name,
        "Model": model_name,
        "Doğruluk_%": round(100.0 * acc, 2),
        "Hata_%": round(100.0 * (1.0 - acc), 2),
        "F1": round(float(f1_score(y_te, pred, average="binary" if is_bin else "macro")), 4),
        "ROC_AUC": round(auc, 4) if auc is not None else None,
        "CV_5Kat_%": round(100.0 * cv_acc, 2),
    }


def load_and_train() -> dict:
    """2025 verisini yükler; 2 ve 4 sınıflı Naive Bayes & Logistic Regression modellerini eğitir."""
    df = pd.read_csv(DATA_PATH)
    X = df[FEATURE_COLS]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Sınıf eşikleri veriden dinamik hesaplanır (yeni yıl verisi geldiğinde otomatik güncellenir).
    carbon_median = float(df["carbon_intensity"].median())
    y_2 = (df["carbon_intensity"] > carbon_median).astype(int)
    y_4, q_edges = pd.qcut(df["carbon_intensity"], q=4, labels=CLASS_4_LABELS, retbins=True)

    # Tek ortak stratified bölme: 2 sınıf ve 4 sınıf modelleri birebir aynı 1.752 saat üzerinde test edilir.
    X_tr, X_te, y_tr2, y_te2, y_tr4, y_te4 = train_test_split(
        X, y_2, y_4, test_size=0.20, stratify=y_4, random_state=42
    )

    nb_2 = _make_naive_bayes().fit(X_tr, y_tr2)
    lr_2 = _make_logreg().fit(X_tr, y_tr2)
    nb_4 = _make_naive_bayes().fit(X_tr, y_tr4)
    lr_4 = _make_logreg().fit(X_tr, y_tr4)

    task_2 = "2 Sınıf (Düşük vs Yüksek Karbon)"
    task_4 = "4 Sınıf (Çok Temiz .. Çok Kirli)"

    rows = [
        _evaluate(task_2, "Gaussian Naive Bayes", nb_2, X, y_2, X_te, y_te2, cv, is_bin=True),
        _evaluate(task_2, "Logistic Regression", lr_2, X, y_2, X_te, y_te2, cv, is_bin=True),
        _evaluate(task_4, "Gaussian Naive Bayes", nb_4, X, y_4, X_te, y_te4, cv, is_bin=False),
        _evaluate(task_4, "Logistic Regression", lr_4, X, y_4, X_te, y_te4, cv, is_bin=False),
    ]

    # Adlandırılmış Pipeline adımı ("model") sayesinde özellik katsayıları güvenli okunur.
    coefs_df = pd.DataFrame({
        "Özellik": FEATURE_COLS,
        "Katsayı": lr_2.named_steps["model"].coef_[0],
    }).sort_values("Katsayı", ascending=True)

    cm_nb2 = confusion_matrix(y_te2, nb_2.predict(X_te))
    cm_lr2 = confusion_matrix(y_te2, lr_2.predict(X_te))
    cm_nb4 = confusion_matrix(y_te4, nb_4.predict(X_te), labels=CLASS_4_LABELS)
    cm_lr4 = confusion_matrix(y_te4, lr_4.predict(X_te), labels=CLASS_4_LABELS)

    return {
        "df": df,
        "nb_2": nb_2,
        "lr_2": lr_2,
        "nb_4": nb_4,
        "lr_4": lr_4,
        "carbon_median": carbon_median,
        "q_edges": [float(e) for e in q_edges],
        "metrics_df": pd.DataFrame(rows),
        "coefs_df": coefs_df,
        "X_te": X_te,
        "y_te2": y_te2,
        "y_te4": y_te4,
        "cm_nb2": cm_nb2,
        "cm_lr2": cm_lr2,
        "cm_nb4": cm_nb4,
        "cm_lr4": cm_lr4,
        "n_test": int(len(X_te)),
    }


def predict_one(
    models: dict,
    month: int,
    hour: int,
    solar_mw: float,
    wind_mw: float,
    hydro_mw: float,
    demand_mw: float,
    irradiance: float,
    wind_speed: float,
    temp_c: float,
) -> dict:
    """Tek bir saat senaryosu için 2 ve 4 sınıflı NB & LogReg tahminlerini döndürür."""
    hour_angle = 2.0 * np.pi * hour / 24.0
    month_angle = 2.0 * np.pi * (month - 1) / 12.0

    # DataFrame sütun adları eğitimdeki FEATURE_COLS ile birebir aynı verilir.
    X_pt = pd.DataFrame([{
        "total_solar_mwh": float(solar_mw),
        "wind": float(wind_mw),
        "hydro_mwh": float(hydro_mw),
        "consumption_mwh": float(demand_mw),
        "solar_irradiance": float(irradiance),
        "wind_speed_50m": float(wind_speed),
        "turkey_avg_temp_c": float(temp_c),
        "hour_sin": float(np.sin(hour_angle)),
        "hour_cos": float(np.cos(hour_angle)),
        "month_sin": float(np.sin(month_angle)),
        "month_cos": float(np.cos(month_angle)),
    }])

    nb2_p = float(models["nb_2"].predict_proba(X_pt)[0, 1])
    lr2_p = float(models["lr_2"].predict_proba(X_pt)[0, 1])
    nb4_map = dict(zip(models["nb_4"].classes_, models["nb_4"].predict_proba(X_pt)[0]))
    lr4_map = dict(zip(models["lr_4"].classes_, models["lr_4"].predict_proba(X_pt)[0]))

    return {
        "nb2_label": "Yüksek Karbon" if nb2_p >= 0.5 else "Düşük Karbon",
        "lr2_label": "Yüksek Karbon" if lr2_p >= 0.5 else "Düşük Karbon",
        "nb2_prob": nb2_p,
        "lr2_prob": lr2_p,
        "nb4_pred": str(models["nb_4"].predict(X_pt)[0]),
        "lr4_pred": str(models["lr_4"].predict(X_pt)[0]),
        "nb4_probs": {k: float(nb4_map[k]) for k in CLASS_4_LABELS},
        "lr4_probs": {k: float(lr4_map[k]) for k in CLASS_4_LABELS},
        "ren_share": 100.0 * (solar_mw + wind_mw + hydro_mw) / max(demand_mw, 1.0),
    }


def save_charts(m: dict) -> None:
    """Doğruluk/ROC ve Karmaşıklık Matrisi grafiklerini PNG olarak kaydeder."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    res = m["metrics_df"]

    def _acc(task_prefix: str, model_name: str) -> float:
        mask = res["Görev"].str.startswith(task_prefix) & (res["Model"] == model_name)
        return float(res.loc[mask, "Doğruluk_%"].iloc[0])

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    x = np.arange(2)
    nb_accs = [_acc("2 Sınıf", "Gaussian Naive Bayes"), _acc("4 Sınıf", "Gaussian Naive Bayes")]
    lr_accs = [_acc("2 Sınıf", "Logistic Regression"), _acc("4 Sınıf", "Logistic Regression")]

    b1 = axes[0].bar(x - 0.17, nb_accs, 0.34, label="Gaussian Naive Bayes", color="#f59e0b")
    b2 = axes[0].bar(x + 0.17, lr_accs, 0.34, label="Logistic Regression", color="#16a34a")
    for bar in list(b1) + list(b2):
        v = bar.get_height()
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            v + 1,
            f"%{v:.1f}\n(Hata %{100.0 - v:.1f})",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
        )
    axes[0].set(
        ylim=(0, 112),
        xticks=x,
        xticklabels=["2 Sınıf\n(Düşük vs Yüksek)", "4 Sınıf\n(Çok Temiz .. Çok Kirli)"],
        ylabel="Test Doğruluğu (%)",
        title="Naive Bayes vs. Logistic Regression",
    )
    axes[0].legend(loc="lower right", fontsize=9)

    for name, col, mdl in [("Gaussian Naive Bayes", "#f59e0b", m["nb_2"]), ("Logistic Regression", "#16a34a", m["lr_2"])]:
        probs = mdl.predict_proba(m["X_te"])[:, 1]
        fpr, tpr, _ = roc_curve(m["y_te2"], probs)
        axes[1].plot(fpr, tpr, lw=2.3, color=col, label=f"{name} (AUC={roc_auc_score(m['y_te2'], probs):.3f})")
    axes[1].plot([0, 1], [0, 1], "--", color="#64748b", label="Rastgele (AUC=0.500)")
    axes[1].set(title="2 Sınıflı Karbon ROC Eğrisi (gCO$_2$eq/kWh)", xlabel="Yanlış Pozitif (FPR)", ylabel="Doğru Pozitif (TPR)")
    axes[1].legend(loc="lower right", fontsize=9)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "nb_vs_logreg_results.png", dpi=150)
    plt.close()

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.8))
    ConfusionMatrixDisplay(m["cm_nb2"], display_labels=["Düşük", "Yüksek"]).plot(ax=axes[0, 0], cmap="Oranges", colorbar=False)
    axes[0, 0].set_title(f"2 Sınıf — Gaussian Naive Bayes (%{nb_accs[0]:.2f})")
    ConfusionMatrixDisplay(m["cm_lr2"], display_labels=["Düşük", "Yüksek"]).plot(ax=axes[0, 1], cmap="Greens", colorbar=False)
    axes[0, 1].set_title(f"2 Sınıf — Logistic Regression (%{lr_accs[0]:.2f})")
    ConfusionMatrixDisplay(m["cm_nb4"], display_labels=CLASS_4_LABELS).plot(ax=axes[1, 0], cmap="Oranges", colorbar=False)
    axes[1, 0].set_title(f"4 Sınıf — Gaussian Naive Bayes (%{nb_accs[1]:.2f})")
    ConfusionMatrixDisplay(m["cm_lr4"], display_labels=CLASS_4_LABELS).plot(ax=axes[1, 1], cmap="Greens", colorbar=False)
    axes[1, 1].set_title(f"4 Sınıf — Logistic Regression (%{lr_accs[1]:.2f})")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "confusion_matrices.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    trained = load_and_train()
    print(trained["metrics_df"].to_string(index=False))
    save_charts(trained)
    print(f"\nGrafikler kaydedildi -> {FIGURES_DIR}")
