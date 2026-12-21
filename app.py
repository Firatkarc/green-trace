"""GREEN TRACE — 3 Sekmeli Streamlit Web Uygulaması."""

import pandas as pd
import plotly.express as px
import streamlit as st

from code_viewer import render_repo_explorer
from model import CLASS_4_LABELS, FIGURES_DIR, load_and_train, predict_one, save_charts

# Hazır senaryo düğmeleri için örnek saat değerleri
PRESETS = {
    "sunny_noon": {"month": 5, "hour": 13, "solar_mw": 14500, "wind_mw": 4500, "hydro_mw": 7500, "demand_mw": 40000, "irradiance": 820, "wind_speed": 6.0, "temp_c": 22.0},
    "windy_evening": {"month": 8, "hour": 21, "solar_mw": 0, "wind_mw": 9200, "hydro_mw": 6500, "demand_mw": 43000, "irradiance": 0, "wind_speed": 11.5, "temp_c": 25.0},
    "evening_peak": {"month": 7, "hour": 20, "solar_mw": 50, "wind_mw": 2500, "hydro_mw": 5500, "demand_mw": 52000, "irradiance": 0, "wind_speed": 4.0, "temp_c": 30.0},
    "winter_night": {"month": 1, "hour": 4, "solar_mw": 0, "wind_mw": 1800, "hydro_mw": 3500, "demand_mw": 33000, "irradiance": 0, "wind_speed": 2.5, "temp_c": 2.0},
}


@st.cache_resource(show_spinner="Modeller hazırlanıyor...")
def get_models() -> dict:
    """Modelleri bir kez eğitip önbelleğe alır; eksik grafik varsa üretir."""
    models = load_and_train()
    if not (FIGURES_DIR / "nb_vs_logreg_results.png").exists() or not (FIGURES_DIR / "confusion_matrices.png").exists():
        save_charts(models)
    return models


def fmt_tr(value: float, decimals: int = 2) -> str:
    """Sayıları Türkçe ondalık virgülüyle biçimlendirir."""
    return f"{value:.{decimals}f}".replace(".", ",")


def _get_err(metrics_df: pd.DataFrame, task_prefix: str, model_name: str) -> float:
    mask = metrics_df["Görev"].str.startswith(task_prefix) & (metrics_df["Model"] == model_name)
    return float(metrics_df.loc[mask, "Hata_%"].iloc[0])


def _get_coef(coefs_df: pd.DataFrame, feature: str) -> float:
    return float(coefs_df.loc[coefs_df["Özellik"] == feature, "Katsayı"].iloc[0])


def _apply_preset(key: str) -> None:
    for k, v in PRESETS[key].items():
        st.session_state[f"s_{k}"] = v


def _set_val(key: str, value: float | int) -> None:
    st.session_state[key] = value


def slider_row(label: str, key: str, min_v, max_v, step, low_v, high_v, low_lbl: str = "Düşük", high_lbl: str = "Yüksek", fmt: str | None = None):
    """Tek bir özellik için kaydırıcı ile hızlı Düşük/Yüksek düğmelerini çizer."""
    c_sl, c_lo, c_hi = st.columns([2.8, 0.95, 0.95], vertical_alignment="bottom")
    val = c_sl.slider(label, min_v, max_v, key=key, step=step, format=fmt)
    c_lo.button(low_lbl, key=f"{key}_lo", on_click=_set_val, args=(key, low_v), width="stretch")
    c_hi.button(high_lbl, key=f"{key}_hi", on_click=_set_val, args=(key, high_v), width="stretch")
    return val


def main() -> None:
    st.set_page_config(page_title="GREEN TRACE — Naive Bayes vs. Logistic Regression", page_icon="⚡", layout="wide")
    if "s_month" not in st.session_state:
        _apply_preset("sunny_noon")

    models = get_models()
    edges = models["q_edges"]

    st.title("⚡ GREEN TRACE: Naive Bayes vs. Logistic Regression")
    st.caption("2025 Türkiye Elektrik Şebekesi (8.760 Saat • EPİAŞ + NASA POWER + IPCC/Ember) | Karbon Yoğunluğu Sınıfı Tahmini")

    tab1, tab2, tab3 = st.tabs([
        "🎛️ Canlı Simülatör (NB vs. LogReg)",
        "📊 Sonuçlar ve Bulgular",
        "💻 Kodlar ve Dosyalar (GitHub)",
    ])

    with tab1:
        b1, b2, b3, b4 = st.columns(4)
        b1.button("☀️ Güneşli Bahar Öğlesi", on_click=_apply_preset, args=("sunny_noon",), width="stretch")
        b2.button("💨 Rüzgarlı Temiz Akşam", on_click=_apply_preset, args=("windy_evening",), width="stretch")
        b3.button("⚡ Akşam Yüksek Talep", on_click=_apply_preset, args=("evening_peak",), width="stretch")
        b4.button("🌑 Kış Gece Düşük Yenilenebilir", on_click=_apply_preset, args=("winter_night",), width="stretch")

        left, right = st.columns([1.25, 1.75])
        with left:
            month = slider_row("Ay", "s_month", 1, 12, 1, 1, 7, "Kış", "Yaz", fmt="%d. Ay")
            hour = slider_row("Saat (UTC+3)", "s_hour", 0, 23, 1, 3, 13, "Gece", "Öğle", fmt="%02d:00")
            solar_mw = slider_row("Toplam Güneş Üretimi (MWh)", "s_solar_mw", 0, 20000, 250, 0, 15000)
            wind_mw = slider_row("Rüzgar Üretimi (MWh)", "s_wind_mw", 0, 11000, 200, 1500, 9000)
            hydro_mw = slider_row("Hidroelektrik Üretimi (MWh)", "s_hydro_mw", 500, 20000, 250, 2500, 12000)
            demand_mw = slider_row("Elektrik Talebi (MWh)", "s_demand_mw", 22000, 59500, 500, 31000, 52000)
            irradiance = slider_row("Güneş Işınımı (W/m²)", "s_irradiance", 0, 1030, 20, 0, 850)
            wind_speed = slider_row("50m Rüzgar Hızı (m/s)", "s_wind_speed", 1.0, 15.0, 0.2, 2.5, 11.0)
            temp_c = slider_row("Türkiye Ort. Sıcaklık (°C)", "s_temp_c", -5.0, 40.0, 0.5, 3.0, 32.0)

        pred = predict_one(models, month, hour, solar_mw, wind_mw, hydro_mw, demand_mw, irradiance, wind_speed, temp_c)

        with right:
            c1, c2, c3 = st.columns(3)
            c1.info(f"**Gaussian Naive Bayes**  \n4 Sınıf: **{pred['nb4_pred']}**  \n2 Sınıf: **{pred['nb2_label']}** (`%{100 * pred['nb2_prob']:.1f}`)")
            c2.success(f"**Logistic Regression**  \n4 Sınıf: **{pred['lr4_pred']}**  \n2 Sınıf: **{pred['lr2_label']}** (`%{100 * pred['lr2_prob']:.1f}`)")
            c3.metric("Yenilenebilir / Talep", f"%{pred['ren_share']:.1f}", "Güneş + Rüzgar + Hidro")

            prob_rows = [
                {"Sınıf": lbl, "Model": mdl, "Olasılık_%": 100.0 * probs[lbl]}
                for lbl in CLASS_4_LABELS
                for mdl, probs in [("Gaussian Naive Bayes", pred["nb4_probs"]), ("Logistic Regression", pred["lr4_probs"])]
            ]
            fig = px.bar(
                pd.DataFrame(prob_rows), x="Sınıf", y="Olasılık_%", color="Model", barmode="group", text="Olasılık_%",
                color_discrete_map={"Gaussian Naive Bayes": "#f59e0b", "Logistic Regression": "#16a34a"},
                title="4 Karbon Sınıfı İçin Canlı Tahmin Olasılıkları (%)",
            )
            fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig.update_layout(yaxis_range=[0, 112], height=430)
            st.plotly_chart(fig, width="stretch")

            st.caption(
                f"Eşikler (gCO₂eq/kWh): Çok Temiz < {edges[1]:.1f} • "
                f"Temiz {edges[1]:.1f}–{edges[2]:.1f} • Kirli {edges[2]:.1f}–{edges[3]:.1f} • Çok Kirli > {edges[3]:.1f}"
            )

    with tab2:
        metrics_df = models["metrics_df"]
        coefs_df = models["coefs_df"]
        st.dataframe(metrics_df, width="stretch", hide_index=True)

        nb2_err = _get_err(metrics_df, "2 Sınıf", "Gaussian Naive Bayes")
        lr2_err = _get_err(metrics_df, "2 Sınıf", "Logistic Regression")
        nb4_err = _get_err(metrics_df, "4 Sınıf", "Gaussian Naive Bayes")
        lr4_err = _get_err(metrics_df, "4 Sınıf", "Logistic Regression")

        solar_c = _get_coef(coefs_df, "total_solar_mwh")
        hydro_c = _get_coef(coefs_df, "hydro_mwh")
        wind_c = _get_coef(coefs_df, "wind")
        demand_c = _get_coef(coefs_df, "consumption_mwh")

        nb2_wrong = int(models["cm_nb2"].sum() - models["cm_nb2"].trace())
        lr2_wrong = int(models["cm_lr2"].sum() - models["cm_lr2"].trace())
        cm4 = models["cm_lr4"]
        non_adj_err = int(sum(cm4[i, j] for i in range(4) for j in range(4) if abs(i - j) >= 2))
        extreme_err = int(cm4[0, 3] + cm4[3, 0])

        col_a, col_b = st.columns(2)
        with col_a:
            fig_err = px.bar(
                metrics_df, x="Görev", y="Hata_%", color="Model", barmode="group", text="Hata_%",
                color_discrete_map={"Gaussian Naive Bayes": "#f59e0b", "Logistic Regression": "#16a34a"},
                title="Test Hata Oranı (% — Düşük = İyi)",
            )
            fig_err.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
            fig_err.update_layout(yaxis_range=[0, 45], height=370)
            st.plotly_chart(fig_err, width="stretch")
            st.caption(
                f"Sonuç: Logistic Regression 2 sınıfta hatayı %{fmt_tr(nb2_err)}'ten %{fmt_tr(lr2_err)}'ye, "
                f"4 sınıfta ise %{fmt_tr(nb4_err)}'ten %{fmt_tr(lr4_err)}'e düşürmüştür."
            )

        with col_b:
            fig_coef = px.bar(
                coefs_df, x="Katsayı", y="Özellik", orientation="h", color="Katsayı",
                color_continuous_scale="RdYlGn_r", title="Logistic Regression Katsayıları (+ Kirli, - Temiz)",
            )
            fig_coef.update_layout(height=370, coloraxis_showscale=False)
            st.plotly_chart(fig_coef, width="stretch")
            st.caption(
                f"Sonuç: Güneş ({fmt_tr(solar_c)}), hidroelektrik ({fmt_tr(hydro_c)}) ve rüzgar ({fmt_tr(wind_c)}) "
                f"arttıkça karbon düşer; tüketim (+{fmt_tr(demand_c)}) arttıkça karbon yükselir."
            )

        i1, i2 = st.columns(2)
        with i1:
            if (FIGURES_DIR / "nb_vs_logreg_results.png").exists():
                st.image(str(FIGURES_DIR / "nb_vs_logreg_results.png"), caption="Doğruluk / Hata ve ROC Eğrisi")
            adj_text = (
                f"hatalarının tamamını yalnızca **komşu sınıflar** arasında yapmış (`Çok Temiz ↔ Çok Kirli` arası `{extreme_err}` hata)"
                if non_adj_err == 0
                else f"komşu dışı hataları yalnızca `{non_adj_err}` adet ile sınırlı kalmış (`Çok Temiz ↔ Çok Kirli` arası `{extreme_err}` hata)"
            )
            st.markdown(
                "#### 🔍 Veri Seti ve Modellerden Çıkarılan Temel Bulgular\n"
                f"- **Güneşli ve Rüzgarlı Gündüz Saatleri:** Güneş ışınımı yüksek, yenilenebilir üretim (güneş + rüzgar + hidro) güçlü ve elektrik talebi dengeli olduğunda (özellikle ilkbahar ve yaz öğle saatleri), şebeke **Çok Temiz / Düşük Karbon** (`< {fmt_tr(edges[1], 1)} gCO₂eq/kWh`) sınıfına geçmektedir.\n"
                f"- **Gece ve Yüksek Talep Koşulları:** Güneş üretimi sıfıra indiğinde, rüzgar zayıf kaldığında veya elektrik tüketimi yükseldiğinde fosil kaynaklı baz yük devreye girdiği için şebeke ağırlıklı olarak **Kirli / Çok Kirli** (`> {fmt_tr(edges[2], 1)} gCO₂eq/kWh`) sınıfında çalışmaktadır.\n"
                f"- **Algoritmaların Veri Üzerindeki Davranışı:** {models['n_test']} saatlik test setinde 2 sınıfta Logistic Regression yalnızca **{lr2_wrong}** hata (`%{fmt_tr(lr2_err)}`) yaparken Naive Bayes **{nb2_wrong}** hata (`%{fmt_tr(nb2_err)}`) yapmıştır. 4 sınıfta ise Logistic Regression {adj_text}, Naive Bayes özellikle orta sınıflarda (`Temiz / Kirli`) karışıklık yaşamıştır.\n"
                "- **Temel Neden:** Karbon yoğunluğu, yenilenebilir üretim ile talep arasındaki ortak dengeye bağlıdır; hava ve zaman değişkenleri de birbirinden bağımsız olmadığı için Logistic Regression gerçek şebeke davranışını Naive Bayes'e göre çok daha doğru yakalamaktadır."
            )
        with i2:
            if (FIGURES_DIR / "confusion_matrices.png").exists():
                st.image(str(FIGURES_DIR / "confusion_matrices.png"), caption="2 Sınıf ve 4 Sınıf Karmaşıklık Matrisleri")

    with tab3:
        render_repo_explorer()


if __name__ == "__main__":
    main()
