"""Dashboard Web local de Pocho en Streamlit (3 pestañas)."""

from __future__ import annotations

import io
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
import db
from ml import learner
from utils.net import build_external_links, ra_dec_to_sexagesimal

st.set_page_config(
    page_title=f"{config.APP_NAME} -- Descubrimiento Astronomico",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Inicializar esquema SQLite al arrancar
db.init_db()


LABEL_BUTTONS = [
    ("Planeta Candidato", "CONFIRMED_PLANET", "primary"),
    ("Variable Válida", "CONFIRMED_VARIABLE", "primary"),
    ("Anomalía Real", "CONFIRMED_ANOMALY", "primary"),
    ("FP: Ruido", "FP_NOISE", "secondary"),
    ("FP: Binaria", "FP_BINARY", "secondary"),
    ("FP: Contaminación", "FP_CONTAMINATION", "secondary"),
    ("FP: Otro", "FP_OTHER", "secondary"),
]

SIGNAL_LABELS = {
    "exoplanet_candidate": "Candidato a Exoplaneta",
    "single_transit_candidate": "Transito Unico (Plan C)",
    "eclipsing_binary": "Binaria Eclipsante",
    "variable_star": "Estrella Variable",
    "astrometric_anomaly": "Anomalia Astrometrica",
    "morphological_anomaly": "Anomalia Morfologica (Plan C)",
}


def _fmt_num(val: Any, decimals: int = 4, fallback: str = "N/A") -> str:
    if val is None:
        return fallback
    try:
        return f"{float(val):.{decimals}f}"
    except Exception:
        return fallback


def _render_tess_plots(cand: dict[str, Any]) -> None:
    plot_data = cand.get("plot_data", {})
    raw_t = plot_data.get("raw_time", [])
    raw_f = plot_data.get("raw_flux", [])
    folded_p = plot_data.get("folded_phase", [])
    folded_f = plot_data.get("folded_flux", [])
    binned_p = plot_data.get("binned_phase", [])
    binned_f = plot_data.get("binned_flux", [])
    pg_p = plot_data.get("periodogram_period", [])
    pg_pw = plot_data.get("periodogram_power", [])
    best_period = cand.get("period_days") or plot_data.get("best_period")
    detector = plot_data.get("detector", "TESS")

    # 1. Curva de luz completa
    fig_raw = go.Figure()
    fig_raw.add_trace(
        go.Scattergl(
            x=raw_t,
            y=raw_f,
            mode="markers",
            marker=dict(size=3, color="#3b82f6", opacity=0.7),
            name="Flujo normalizado",
        )
    )
    fig_raw.update_layout(
        title=f"Curva de luz completa — {cand['target_id']}",
        xaxis_title="Tiempo (BTJD / días)",
        yaxis_title="Flujo normalizado",
        height=320,
        margin=dict(l=40, r=20, t=45, b=40),
    )
    st.plotly_chart(fig_raw, width="stretch")

    col_fold, col_pg = st.columns(2)

    # 2. Curva plegada en fase con puntos individuales + binned en línea roja
    with col_fold:
        fig_fold = go.Figure()
        fig_fold.add_trace(
            go.Scattergl(
                x=folded_p,
                y=folded_f,
                mode="markers",
                marker=dict(size=4, color="#94a3b8", opacity=0.45),
                name="Puntos individuales",
            )
        )
        if binned_p and binned_f:
            fig_fold.add_trace(
                go.Scatter(
                    x=binned_p,
                    y=binned_f,
                    mode="lines+markers",
                    line=dict(color="#ef4444", width=2.5),
                    marker=dict(size=4, color="#ef4444"),
                    name="Mediana binneada (50 bins)",
                )
            )
        fig_fold.update_layout(
            title=f"Curva plegada en fase (P = {_fmt_num(best_period, 5)} d)",
            xaxis_title="Fase orbital [-0.5, 0.5]",
            yaxis_title="Flujo normalizado",
            height=340,
            margin=dict(l=40, r=20, t=45, b=40),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        )
        st.plotly_chart(fig_fold, width="stretch")

    # 3. Periodograma con línea vertical en el período detectado
    with col_pg:
        fig_pg = go.Figure()
        fig_pg.add_trace(
            go.Scatter(
                x=pg_p,
                y=pg_pw,
                mode="lines",
                line=dict(color="#10b981", width=1.6),
                name=f"Potencia ({detector})",
            )
        )
        if best_period is not None:
            fig_pg.add_vline(
                x=float(best_period),
                line_dash="dash",
                line_color="#ef4444",
                annotation_text=f"P={float(best_period):.4f} d",
                annotation_position="top right",
            )
        fig_pg.update_layout(
            title=f"Periodograma ({detector})",
            xaxis_title="Período (días)",
            yaxis_title="Potencia",
            height=340,
            margin=dict(l=40, r=20, t=45, b=40),
        )
        st.plotly_chart(fig_pg, width="stretch")


def _render_gaia_plots(cand: dict[str, Any]) -> None:
    plot_data = cand.get("plot_data", {})
    bg_bprp = plot_data.get("bg_bp_rp", [])
    bg_mg = plot_data.get("bg_abs_mag_g", [])
    cand_bprp = plot_data.get("cand_bp_rp")
    cand_mg = plot_data.get("cand_abs_mag_g")
    metrics = plot_data.get("astrometric_metrics", {})

    col_hr, col_tbl = st.columns([3, 2])

    with col_hr:
        fig_hr = go.Figure()
        if bg_bprp and bg_mg:
            fig_hr.add_trace(
                go.Scattergl(
                    x=bg_bprp,
                    y=bg_mg,
                    mode="markers",
                    marker=dict(size=5, color="#94a3b8", opacity=0.45),
                    name="Muestra de fondo del lote (400)",
                )
            )
        if cand_bprp is not None and cand_mg is not None:
            fig_hr.add_trace(
                go.Scatter(
                    x=[cand_bprp],
                    y=[cand_mg],
                    mode="markers",
                    marker=dict(size=14, color="#ef4444", symbol="star", line=dict(width=1.5, color="#ffffff")),
                    name=cand["target_id"],
                )
            )
        fig_hr.update_yaxes(autorange="reversed")
        fig_hr.update_layout(
            title=f"Diagrama Hertzsprung-Russell — {cand['target_id']} ({plot_data.get('gaia_table', 'Gaia')})",
            xaxis_title="Color BP - RP (mag)",
            yaxis_title="Magnitud Absoluta M_G (mag)",
            height=420,
            margin=dict(l=40, r=20, t=45, b=40),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        )
        st.plotly_chart(fig_hr, width="stretch")

    with col_tbl:
        st.subheader("Métricas Astrométricas")
        if metrics:
            df_m = pd.DataFrame(
                [{"Métrica": k, "Valor": v} for k, v in metrics.items()]
            )
            st.dataframe(df_m, width="stretch", hide_index=True, height=360)
        else:
            features = cand.get("features", {})
            df_f = pd.DataFrame(
                [{"Feature": k, "Valor": v} for k, v in features.items()]
            )
            st.dataframe(df_f, width="stretch", hide_index=True, height=360)


def _format_markdown_report(confirmed: list[dict[str, Any]]) -> str:
    lines: list[str] = [
        f"# Reporte de Hallazgos Validados — {config.APP_NAME}",
        "",
        f"Total de candidatos confirmados: **{len(confirmed)}**",
        "",
    ]
    for cand in confirmed:
        ra = float(cand["ra"])
        dec = float(cand["dec"])
        ra_sex, dec_sex = ra_dec_to_sexagesimal(ra, dec)
        links = build_external_links(cand["target_id"], ra, dec, cand["source"])
        src = cand["source"]
        status = cand["user_status"]
        sig_type = cand["signal_type"]

        if status == "CONFIRMED_PLANET":
            channel = "ExoFOP-TESS (CTOI) / Planet Hunters TESS"
        elif status == "CONFIRMED_VARIABLE" or sig_type in ("variable_star", "eclipsing_binary"):
            channel = "VSX (AAVSO International Variable Star Index)"
        else:
            channel = "RNAAS (Research Notes of the AAS) / seguimiento astrométrico"

        lines.extend(
            [
                f"## {cand['target_id']} — `{status}`",
                f"- **Fuente:** {src} | **Tipo de señal:** `{sig_type}`",
                f"- **Canal sugerido:** {channel}",
                f"- **Coordenadas (ICRS grados):** `RA = {ra:.6f}°`, `Dec = {dec:+.6f}°`",
                f"- **Coordenadas (Sexagesimal):** `RA = {ra_sex}`, `Dec = {dec_sex}`",
                f"- **Magnitud ({'Tmag' if src == 'TESS' else 'Gmag'}):** `{_fmt_num(cand.get('mag'), 4)}`",
            ]
        )

        if src == "TESS":
            depth = cand.get("depth_or_amp")
            depth_ppm = f"{float(depth) * 1e6:.0f} ppm ({float(depth) * 100:.3f}%)" if depth is not None else "N/A"
            feats = cand.get("features", {})
            dur_ratio = feats.get("bls_duration_ratio")
            period = cand.get("period_days")
            dur_hr = (
                f"{float(dur_ratio) * float(period) * 24.0:.2f} h"
                if (dur_ratio and period)
                else "N/A"
            )
            lines.extend(
                [
                    f"- **Período (días):** `{_fmt_num(period, 6)}`",
                    f"- **Época T0 (BJD):** `{_fmt_num(cand.get('t0_bjd'), 6)}`",
                    f"- **Profundidad / Amplitud:** `{depth_ppm}`",
                    f"- **Duración estimada del tránsito:** `{dur_hr}`",
                ]
            )
        else:
            feats = cand.get("features", {})
            lines.extend(
                [
                    f"- **RUWE:** `{_fmt_num(feats.get('ruwe', cand.get('depth_or_amp')), 4)}`",
                    f"- **Paralaje (mas):** `{_fmt_num(feats.get('parallax'), 4)}`",
                    f"- **Magnitud Absoluta M_G:** `{_fmt_num(feats.get('abs_mag_g'), 4)}`",
                    f"- **Astrometric Excess Noise (sig):** `{_fmt_num(feats.get('astrometric_excess_noise'), 4)}` (`{_fmt_num(feats.get('astrometric_excess_noise_sig'), 2)}σ`)",
                ]
            )

        lines.extend(
            [
                f"- **Puntajes:** Heurístico `{_fmt_num(cand.get('heuristic_score'), 3)}` | ML `{_fmt_num(cand.get('ml_score'), 3, 'Cold-Start')}` | Final `{_fmt_num(cand.get('final_score'), 3)}`",
                f"- **Notas del investigador:** {cand.get('user_notes') or '_Sin notas_'}",
                f"- **Verificación:** [Aladin Lite]({links['Aladin Lite']}) | [ExoFOP-TESS]({links['ExoFOP-TESS']}) | [VSX]({links['VSX (AAVSO)']}) | [SIMBAD]({links['SIMBAD']})",
                "",
                "---",
                "",
            ]
        )

    return "\n".join(lines)


# --- Sidebar Global ---
with st.sidebar:
    st.title(f"POCHO -- {config.APP_NAME}")
    st.caption(config.APP_SUBTITLE)
    st.divider()

    st.subheader("Filtros de Inspección")
    filter_source = st.selectbox("Fuente", ["ALL", "TESS", "GAIA", "TESS_MULTIVIEW"], index=0)
    filter_signal = st.selectbox(
        "Tipo de señal",
        ["ALL"] + list(config.SIGNAL_TYPES),
        index=0,
    )
    filter_status = st.selectbox(
        "Estado de revisión",
        ["PENDING", "ALL", "CONFIRMED_ALL"] + [s for s in config.USER_STATUS_OPTIONS if s != "PENDING"],
        index=0,
    )
    sort_label = st.selectbox(
        "Ordenar por",
        [
            "Mayor final_score",
            "Máxima incertidumbre (para entrenar más rápido)",
            "Más recientes",
        ],
        index=0,
    )
    sort_map = {
        "Mayor final_score": "final_score",
        "Máxima incertidumbre (para entrenar más rápido)": "uncertainty",
        "Más recientes": "recent",
    }
    order_by = sort_map[sort_label]

    st.divider()
    stats = db.get_db_stats()
    total_scanned = sum(r["n"] for r in stats["scanned"])
    total_cands = sum(r["n"] for r in stats["candidates"])
    total_pending = sum(r["n"] for r in stats["candidates"] if r["user_status"] == "PENDING")
    st.subheader("Estado Local")
    c_s1, c_s2 = st.columns(2)
    c_s1.metric("Escaneadas", total_scanned)
    c_s2.metric("Candidatos", total_cands)
    c_s3, c_s4 = st.columns(2)
    c_s3.metric("Pendientes", total_pending)
    c_s4.metric("DB (MB)", f"{stats['db_size_mb']:.2f}")


# Notificación tras etiquetado o reentrenamiento
if "flash_msg" in st.session_state:
    st.toast(st.session_state.pop("flash_msg"))


tab1, tab2, tab3, tab4 = st.tabs(
    [
        "[1] Inspeccion de Candidatos",
        "[2] Aprendizaje del Modelo (ML)",
        "[3] Exportacion y Reportes",
        "[4] Busqueda Manual",
    ]
)

# ==============================================================================
# PESTAÑA 1: INSPECCIÓN DE CANDIDATOS
# ==============================================================================
with tab1:
    candidates = db.get_candidates(
        source=filter_source,
        signal_type=filter_signal,
        user_status=filter_status,
        order_by=order_by,
    )

    if not candidates:
        st.info(
            "No hay candidatos que coincidan con los filtros actuales. "
            "Ejecutá `python run_scan.py --mode tess --limit 30` o `--mode gaia --limit 1000` para poblar la base."
        )
    else:
        cand_ids = [c["id"] for c in candidates]
        label_by_id = {
            c["id"]: (
                f"{c['target_id']} | {c['source']} | "
                f"{SIGNAL_LABELS.get(c['signal_type'], c['signal_type'])} | "
                f"Score: {c['final_score']:.3f} [{c['user_status']}]"
            )
            for c in candidates
        }

        if (
            "selected_cand_id" not in st.session_state
            or st.session_state["selected_cand_id"] not in cand_ids
        ):
            st.session_state["selected_cand_id"] = cand_ids[0]

        sel_col1, sel_col2 = st.columns([4, 1])
        with sel_col1:
            selected_id = st.selectbox(
                f"Candidatos encontrados ({len(candidates)})",
                options=cand_ids,
                index=cand_ids.index(st.session_state["selected_cand_id"]),
                format_func=lambda cid: label_by_id[cid],
                key="cand_selector",
            )
            st.session_state["selected_cand_id"] = selected_id
        with sel_col2:
            curr_idx = cand_ids.index(selected_id)
            st.markdown("<br>", unsafe_allow_html=True)
            nav_prev, nav_next = st.columns(2)
            if nav_prev.button("◀ Prev", width="stretch", disabled=curr_idx == 0):
                st.session_state["selected_cand_id"] = cand_ids[curr_idx - 1]
                st.rerun()
            if nav_next.button("Next ▶", width="stretch", disabled=curr_idx >= len(cand_ids) - 1):
                st.session_state["selected_cand_id"] = cand_ids[curr_idx + 1]
                st.rerun()

        cand = next(c for c in candidates if c["id"] == selected_id)
        ra = float(cand["ra"])
        dec = float(cand["dec"])
        ra_sex, dec_sex = ra_dec_to_sexagesimal(ra, dec)

        # Tarjetas de métricas principales
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Objetivo", cand["target_id"], help=f"Fuente: {cand['source']} | Estado: {cand['user_status']}")
        m2.metric("Coordenadas (RA, Dec)", f"{ra:.4f}°, {dec:+.4f}°", delta=f"{ra_sex}  {dec_sex}", delta_color="off")
        mag_label = "Magnitud (Tmag)" if cand["source"] == "TESS" else "Magnitud (Gmag)"
        m3.metric(mag_label, _fmt_num(cand.get("mag"), 3))
        if cand["source"] == "TESS":
            m4.metric(
                "Período / Profundidad",
                f"{_fmt_num(cand.get('period_days'), 4)} d",
                delta=f"ΔF: {_fmt_num((cand.get('depth_or_amp') or 0) * 100, 3)}%",
                delta_color="off",
            )
        else:
            m4.metric("RUWE", _fmt_num(cand.get("depth_or_amp"), 3), delta="Anomalía Gaia", delta_color="off")

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Tipo de señal", SIGNAL_LABELS.get(cand["signal_type"], cand["signal_type"]))
        s2.metric("Heuristic Score", _fmt_num(cand.get("heuristic_score"), 3))
        s3.metric("ML Score", _fmt_num(cand.get("ml_score"), 3, "Cold-Start"))
        s4.metric("Final Score", _fmt_num(cand.get("final_score"), 3))

        # Gráficos interactivos
        if cand["source"] == "TESS":
            _render_tess_plots(cand)
        else:
            _render_gaia_plots(cand)

        # Links de verificación visual del entorno
        st.subheader("Verificación Visual y Catálogos Externos")
        links = build_external_links(cand["target_id"], ra, dec, cand["source"])
        link_cols = st.columns(len(links))
        for col, (name, url) in zip(link_cols, links.items()):
            col.link_button(f"[LINK] {name}", url, width="stretch")

        # Panel de Etiquetado (Feedback para ML)
        st.divider()
        st.subheader("Etiquetado (Feedback para Aprendizaje Continuo)")
        notes_input = st.text_area(
            "Notas del investigador (opcional)",
            value=cand.get("user_notes") or "",
            key=f"notes_{cand['id']}",
            height=80,
            placeholder="Ej: tránsito en forma de U limpio, sin vecinos en Aladin Lite...",
        )

        pos_cols = st.columns(3)
        fp_cols = st.columns(4)
        clicked_status: str | None = None

        for col, (btn_label, status_code, btn_type) in zip(pos_cols, LABEL_BUTTONS[:3]):
            if col.button(btn_label, key=f"btn_{cand['id']}_{status_code}", type=btn_type, width="stretch"):
                clicked_status = status_code

        for col, (btn_label, status_code, btn_type) in zip(fp_cols, LABEL_BUTTONS[3:]):
            if col.button(btn_label, key=f"btn_{cand['id']}_{status_code}", type=btn_type, width="stretch"):
                clicked_status = status_code

        if clicked_status is not None:
            db.update_candidate_review(cand["id"], clicked_status, notes_input.strip() or None)
            auto_res = learner.maybe_auto_retrain(cand["source"])
            msg = f"{cand['target_id']} etiquetado como {clicked_status}."
            if auto_res and auto_res.get("trained"):
                msg += f" Modelo {cand['source']} reentrenado automáticamente (ROC-AUC={auto_res['cv_roc_auc']:.3f})."
            st.session_state["flash_msg"] = msg

            # Avanzar automáticamente al siguiente candidato PENDING si existe
            next_pending = db.get_candidates(
                source=filter_source,
                signal_type=filter_signal,
                user_status="PENDING",
                order_by=order_by,
            )
            if next_pending:
                st.session_state["selected_cand_id"] = next_pending[0]["id"]
            else:
                st.session_state.pop("selected_cand_id", None)
            st.rerun()

        with st.expander("Detalle técnico: Features numéricas y Cross-Match oficial"):
            d_col1, d_col2 = st.columns(2)
            with d_col1:
                st.markdown("**Vector `features_json`**")
                st.json(cand.get("features", {}))
            with d_col2:
                st.markdown("**Resultado `crossmatch_json`**")
                st.json(cand.get("crossmatch", {}))


# ==============================================================================
# PESTAÑA 2: APRENDIZAJE DEL MODELO (ML)
# ==============================================================================
with tab2:
    st.header("Motor de Aprendizaje Continuo (Human-in-the-Loop)")
    ml_source = st.radio("Seleccionar modelo por fuente", ["TESS", "GAIA"], horizontal=True)

    cs = learner.get_cold_start_status(ml_source)
    col_cs1, col_cs2, col_cs3 = st.columns(3)
    with col_cs1:
        st.metric("Muestras etiquetadas", f"{cs['n_samples']} / {cs['min_samples']}")
        st.progress(min(1.0, cs["n_samples"] / max(1, cs["min_samples"])))
    with col_cs2:
        st.metric("Positivos (CONFIRMED_*)", f"{cs['n_positives']} / {cs['min_positives']}")
        st.progress(min(1.0, cs["n_positives"] / max(1, cs["min_positives"])))
    with col_cs3:
        st.metric("Negativos (FP_*)", f"{cs['n_negatives']} / {cs['min_negatives']}")
        st.progress(min(1.0, cs["n_negatives"] / max(1, cs["min_negatives"])))

    if cs["ready"]:
        st.success(
            f"Umbral Cold-Start superado para **{ml_source}**. "
            f"Etiquetas nuevas desde último entrenamiento: **{cs['new_labels_since_last_run']} / {config.ML_AUTO_RETRAIN_EVERY}** (reentrenamiento automático)."
        )
    else:
        st.warning(
            f"**Cold-Start activo para {ml_source}:** faltan "
            f"{cs['missing_samples']} muestras totales, "
            f"{cs['missing_positives']} positivos y "
            f"{cs['missing_negatives']} negativos para activar el clasificador RandomForest."
        )

    if st.button("[RETRAIN] Reentrenar y recalcular puntajes", type="primary"):
        res = learner.train_model(ml_source)
        if res.get("trained"):
            st.success(
                f"Modelo {ml_source} reentrenado (Run #{res['run_id']}): "
                f"ROC-AUC={res['cv_roc_auc']:.3f}, Precision={res['cv_precision']:.3f}, "
                f"Recall={res['cv_recall']:.3f}. Candidatos PENDING recalculados: {res['updated_pending']}."
            )
            st.rerun()
        else:
            st.warning(
                f"Aún en Cold-Start ({res['n_samples']}/{config.ML_MIN_SAMPLES} muestras; "
                f"+{res['n_positives']}/-{res['n_negatives']})."
            )

    st.divider()
    runs = db.get_model_runs(ml_source)
    col_evo, col_imp = st.columns(2)

    with col_evo:
        st.subheader(f"Evolución de Métricas CV ({ml_source})")
        if runs:
            df_runs = pd.DataFrame(runs)
            df_runs["run_label"] = [f"Run #{r['id']} (n={r['n_samples']})" for r in runs]
            fig_cv = go.Figure()
            for metric_col, label, color in (
                ("cv_roc_auc", "ROC-AUC", "#3b82f6"),
                ("cv_precision", "Precision", "#10b981"),
                ("cv_recall", "Recall", "#f59e0b"),
            ):
                fig_cv.add_trace(
                    go.Scatter(
                        x=df_runs["run_label"],
                        y=df_runs[metric_col],
                        mode="lines+markers",
                        name=label,
                        line=dict(color=color, width=2.5),
                    )
                )
            fig_cv.update_layout(
                yaxis=dict(range=[0, 1.05], title="Métrica CV"),
                xaxis_title="Corrida de entrenamiento",
                height=340,
                margin=dict(l=40, r=20, t=30, b=40),
            )
            st.plotly_chart(fig_cv, width="stretch")
            st.dataframe(
                df_runs[
                    ["id", "trained_at", "n_samples", "n_positives", "n_negatives", "cv_roc_auc", "cv_precision", "cv_recall"]
                ],
                width="stretch",
                hide_index=True,
            )
        else:
            st.info(f"Todavía no existen entrenamientos registrados para {ml_source}.")

    with col_imp:
        st.subheader(f"Top 8 Features más Importantes ({ml_source})")
        top_imp = learner.get_feature_importances(ml_source, top_k=8)
        if top_imp:
            names = [k for k, _ in reversed(top_imp)]
            vals = [v for _, v in reversed(top_imp)]
            fig_imp = go.Figure(
                go.Bar(
                    x=vals,
                    y=names,
                    orientation="h",
                    marker_color="#6366f1",
                )
            )
            fig_imp.update_layout(
                xaxis_title="Importancia relativa (Gini)",
                yaxis_title="Feature",
                height=380,
                margin=dict(l=40, r=20, t=30, b=40),
            )
            st.plotly_chart(fig_imp, width="stretch")
        else:
            st.info("Las importancias de características aparecerán tras el primer entrenamiento.")


# ==============================================================================
# PESTAÑA 3: EXPORTACIÓN Y REPORTES
# ==============================================================================
with tab3:
    st.header("Exportación de Candidatos Confirmados")
    confirmed = db.get_candidates(user_status="CONFIRMED_ALL", order_by="final_score")

    if not confirmed:
        st.info(
            "Aún no hay candidatos marcados como `CONFIRMED_PLANET`, `CONFIRMED_VARIABLE` o `CONFIRMED_ANOMALY`."
        )
    else:
        export_rows: list[dict[str, Any]] = []
        for c in confirmed:
            ra_sex, dec_sex = ra_dec_to_sexagesimal(float(c["ra"]), float(c["dec"]))
            export_rows.append(
                {
                    "target_id": c["target_id"],
                    "source": c["source"],
                    "user_status": c["user_status"],
                    "signal_type": c["signal_type"],
                    "ra_deg": c["ra"],
                    "dec_deg": c["dec"],
                    "ra_sexagesimal": ra_sex,
                    "dec_sexagesimal": dec_sex,
                    "mag": c["mag"],
                    "period_days": c["period_days"],
                    "t0_bjd": c["t0_bjd"],
                    "depth_or_amp": c["depth_or_amp"],
                    "heuristic_score": c["heuristic_score"],
                    "ml_score": c["ml_score"],
                    "final_score": c["final_score"],
                    "user_notes": c.get("user_notes") or "",
                    "reviewed_at": c.get("reviewed_at") or "",
                }
            )

        df_exp = pd.DataFrame(export_rows)
        st.dataframe(df_exp, width="stretch", hide_index=True)

        csv_buf = io.StringIO()
        df_exp.to_csv(csv_buf, index=False)
        st.download_button(
            label="[CSV] Descargar Reporte CSV",
            data=csv_buf.getvalue().encode("utf-8"),
            file_name="pocho_confirmed_candidates.csv",
            mime="text/csv",
            type="primary",
        )

        st.subheader("Reporte Markdown (listo para ExoFOP-TESS CTOI / VSX AAVSO / RNAAS)")
        md_report = _format_markdown_report(confirmed)
        st.download_button(
            label="[MD] Descargar Reporte Markdown (.md)",
            data=md_report.encode("utf-8"),
            file_name="pocho_confirmed_report.md",
            mime="text/markdown",
        )
        st.code(md_report, language="markdown")


# ==============================================================================
# PESTAÑA 4: BÚSQUEDA MANUAL (PARÁMETROS Y CATEGORÍAS CONFIGURABLES)
# ==============================================================================
with tab4:
    st.header("[MANUAL] Busqueda Manual Configurable")
    st.caption(
        "Ademas de los escaneos predeterminados por consola, aqui podes ajustar categorias, "
        "region celeste, filtros fotometricos/astrometricos y umbrales fisicos antes de lanzar la busqueda."
    )

    manual_mode = st.radio(
        "Elegir pipeline a configurar",
        ["[TESS] Plan A -- TESS (Fotometria)", "[GAIA] Plan B -- Gaia (Astrometria)"],
        horizontal=True,
        key="manual_mode_radio",
    )

    if manual_mode.startswith("[TESS]"):
        preset_tess = st.selectbox(
            "Perfil rápido (Preset)",
            [
                "Predeterminado (SPECS)",
                "Caza estricta de Exoplanetas",
                "Estrellas Variables y Binarias",
            ],
            key="preset_tess",
        )

        # Valores base según preset
        if preset_tess == "Caza estricta de Exoplanetas":
            def_cats = ["exoplanet_candidate"]
            def_tmag_min, def_tmag_max, def_contra = 10.5, 13.0, 0.25
            def_sde, def_snr, def_tr = 8.5, 10.0, 3
            def_ls_amp, def_ls_logfap = 0.005, -6.0
        elif preset_tess == "Estrellas Variables y Binarias":
            def_cats = ["variable_star", "eclipsing_binary"]
            def_tmag_min, def_tmag_max, def_contra = 10.0, 14.0, 0.5
            def_sde, def_snr, def_tr = 7.5, 8.0, 3
            def_ls_amp, def_ls_logfap = 0.003, -6.0
        else:
            def_cats = ["exoplanet_candidate", "eclipsing_binary", "variable_star"]
            def_tmag_min, def_tmag_max, def_contra = (
                config.TESS_TMAG_MIN,
                config.TESS_TMAG_MAX,
                config.TESS_MAX_CONTRATIO,
            )
            def_sde, def_snr, def_tr = config.BLS_MIN_SDE, config.BLS_MIN_SNR, config.BLS_MIN_TRANSITS
            def_ls_amp, def_ls_logfap = config.LS_MIN_AMPLITUDE, -6.0

        st.subheader("1. Categorías y Región Celeste")
        selected_categories = st.multiselect(
            "Categorías de señal a conservar como candidatas",
            options=["exoplanet_candidate", "eclipsing_binary", "variable_star"],
            default=def_cats,
            format_func=lambda k: SIGNAL_LABELS.get(k, k),
            key=f"tess_cats_{preset_tess}",
        )

        sky_mode = st.radio(
            "Selección de cielo",
            ["Coordenadas manuales (RA / Dec)", "Región predefinida (|b| > 20°)"],
            horizontal=True,
            key="tess_sky_mode",
        )

        col_sky1, col_sky2, col_sky3, col_sky4 = st.columns(4)
        if sky_mode.startswith("Coordenadas"):
            ra_in = col_sky1.number_input("RA (°)", min_value=0.0, max_value=360.0, value=150.0, step=1.0)
            dec_in = col_sky2.number_input("Dec (°)", min_value=-90.0, max_value=90.0, value=-30.0, step=1.0)
            rad_in = col_sky3.number_input("Radio (°)", min_value=0.1, max_value=10.0, value=1.5, step=0.25)
            lim_in = col_sky4.number_input("Límite estrellas", min_value=1, max_value=200, value=15, step=5)
        else:
            region_names = [r["name"] for r in config.TESS_DEFAULT_REGIONS]
            chosen_reg_name = col_sky1.selectbox("Región |b| > 20°", region_names)
            chosen_reg = next(r for r in config.TESS_DEFAULT_REGIONS if r["name"] == chosen_reg_name)
            ra_in = float(chosen_reg["ra"])
            dec_in = float(chosen_reg["dec"])
            col_sky2.metric("RA / Dec", f"{ra_in:.2f}° / {dec_in:+.2f}°")
            rad_in = col_sky3.number_input(
                "Radio (°)",
                min_value=0.1,
                max_value=10.0,
                value=float(chosen_reg["radius_deg"]),
                step=0.25,
            )
            lim_in = col_sky4.number_input("Límite estrellas", min_value=1, max_value=200, value=15, step=5)

        st.subheader("2. Filtros del Catálogo TIC")
        col_tic1, col_tic2, col_tic3 = st.columns(3)
        tmag_min = col_tic1.number_input("Tmag mínimo", min_value=4.0, max_value=17.0, value=float(def_tmag_min), step=0.5, key=f"tmag_min_{preset_tess}")
        tmag_max = col_tic2.number_input("Tmag máximo", min_value=4.0, max_value=17.0, value=float(def_tmag_max), step=0.5, key=f"tmag_max_{preset_tess}")
        max_contratio = col_tic3.slider("Contamination ratio máx.", min_value=0.05, max_value=1.0, value=float(def_contra), step=0.05, key=f"contra_{preset_tess}")

        with st.expander("[AVANZADO] Parametros fisicos (Lomb-Scargle / BLS / Vetting)"):
            st.markdown("**Detector 1 — Lomb-Scargle (Variabilidad)**")
            c_ls1, c_ls2, c_ls3, c_ls4 = st.columns(4)
            ls_p_min = c_ls1.number_input("LS período mín (d)", min_value=0.05, max_value=5.0, value=float(config.LS_MIN_PERIOD_DAYS), step=0.05)
            ls_p_max = c_ls2.number_input("LS período máx (d)", min_value=1.0, max_value=30.0, value=float(config.LS_MAX_PERIOD_DAYS), step=1.0)
            ls_logfap = c_ls3.number_input("LS log10(FAP) máx", min_value=-30.0, max_value=-1.0, value=float(def_ls_logfap), step=1.0, key=f"lsfap_{preset_tess}")
            ls_amp = c_ls4.number_input("LS amplitud mín (frac)", min_value=0.0005, max_value=0.2, value=float(def_ls_amp), step=0.001, format="%.4f", key=f"lsamp_{preset_tess}")

            st.markdown("**Detector 2 — Box Least Squares (Tránsitos / Eclipses)**")
            c_bls1, c_bls2, c_bls3, c_bls4, c_bls5 = st.columns(5)
            bls_p_min = c_bls1.number_input("BLS período mín (d)", min_value=0.2, max_value=5.0, value=float(config.BLS_MIN_PERIOD_DAYS), step=0.1)
            bls_p_max = c_bls2.number_input("BLS período máx (d)", min_value=1.0, max_value=25.0, value=float(config.BLS_MAX_PERIOD_DAYS), step=1.0)
            bls_sde = c_bls3.number_input("BLS SDE mín", min_value=3.0, max_value=20.0, value=float(def_sde), step=0.5, key=f"sde_{preset_tess}")
            bls_snr = c_bls4.number_input("BLS SNR mín", min_value=3.0, max_value=25.0, value=float(def_snr), step=0.5, key=f"snr_{preset_tess}")
            bls_tr = c_bls5.number_input("Tránsitos mín", min_value=2, max_value=10, value=int(def_tr), step=1, key=f"tr_{preset_tess}")

            st.markdown("**Vetting heurístico (Exoplaneta vs. Binaria)**")
            c_v1, c_v2, c_v3 = st.columns(3)
            vet_max_depth = c_v1.number_input("Profundidad máx planeta (frac)", min_value=0.005, max_value=0.15, value=float(config.VET_EXOPLANET_MAX_DEPTH), step=0.005, format="%.3f")
            vet_odd_even = c_v2.number_input("Odd/Even diff máx", min_value=0.05, max_value=1.0, value=float(config.VET_MAX_ODD_EVEN_DIFF), step=0.05)
            vet_sec_snr = c_v3.number_input("Eclipse secundario SNR máx", min_value=1.0, max_value=15.0, value=float(config.VET_MAX_SECONDARY_SNR), step=0.5)

        if tmag_min >= tmag_max:
            st.error("`Tmag mínimo` debe ser menor que `Tmag máximo`.")
        elif not selected_categories:
            st.warning("Seleccioná al menos una categoría de señal para buscar.")
        else:
            if st.button("[RUN] Lanzar busqueda manual TESS", type="primary", width="stretch"):
                from pipelines.tess_scanner import scan_tess_region

                prog_bar = st.progress(0.0)
                status_box = st.empty()

                def _tess_cb(frac: float, msg: str) -> None:
                    prog_bar.progress(min(1.0, max(0.0, float(frac))))
                    status_box.info(msg)

                with st.spinner("Ejecutando escaneo TESS personalizado..."):
                    res_t = scan_tess_region(
                        ra=ra_in,
                        dec=dec_in,
                        radius_deg=rad_in,
                        limit=int(lim_in),
                        tmag_min=float(tmag_min),
                        tmag_max=float(tmag_max),
                        max_contratio=float(max_contratio),
                        target_categories=set(selected_categories),
                        ls_min_period=float(ls_p_min),
                        ls_max_period=float(ls_p_max),
                        ls_max_fap=float(10.0 ** ls_logfap),
                        ls_min_amplitude=float(ls_amp),
                        bls_min_period=float(bls_p_min),
                        bls_max_period=float(bls_p_max),
                        bls_min_sde=float(bls_sde),
                        bls_min_snr=float(bls_snr),
                        bls_min_transits=int(bls_tr),
                        vet_exoplanet_max_depth=float(vet_max_depth),
                        vet_max_odd_even_diff=float(vet_odd_even),
                        vet_max_secondary_snr=float(vet_sec_snr),
                        progress_callback=_tess_cb,
                    )

                prog_bar.progress(1.0)
                st.success("Búsqueda manual TESS finalizada.")
                r1, r2, r3, r4, r5 = st.columns(5)
                r1.metric("Procesadas", res_t.get("processed", 0))
                r2.metric("Nuevos candidatos", res_t.get("candidates", 0))
                r3.metric("Objetos conocidos", res_t.get("known_objects", 0))
                r4.metric("Filtradas (categoría)", res_t.get("vetted_out", 0))
                r5.metric("Sin señal / Errores", f"{res_t.get('no_signal', 0)} / {res_t.get('errors', 0)}")
                st.info("Pasa a la pestana [1] Inspeccion de Candidatos para revisar los nuevos hallazgos.")

    else:
        preset_gaia = st.selectbox(
            "Perfil rápido (Preset)",
            [
                "Predeterminado (SPECS)",
                "Compañeras ocultas (RUWE extremo)",
                "Estrellas cercanas y brillantes",
            ],
            key="preset_gaia",
        )

        if preset_gaia == "Compañeras ocultas (RUWE extremo)":
            def_gmin, def_gmax = 10.0, 15.0
            def_rmin, def_rmax = 2.5, 15.0
            def_psnr, def_esig, def_cont = 15.0, 5.0, 5.0
        elif preset_gaia == "Estrellas cercanas y brillantes":
            def_gmin, def_gmax = 8.0, 13.0
            def_rmin, def_rmax = 1.4, 10.0
            def_psnr, def_esig, def_cont = 20.0, 2.0, 4.0
        else:
            def_gmin, def_gmax = config.GAIA_GMAG_MIN, config.GAIA_GMAG_MAX
            def_rmin, def_rmax = config.GAIA_RUWE_MIN, config.GAIA_RUWE_MAX
            def_psnr, def_esig, def_cont = (
                config.GAIA_PARALLAX_SNR_MIN,
                config.GAIA_EXCESS_NOISE_SIG_MIN,
                config.GAIA_IF_CONTAMINATION * 100.0,
            )

        st.subheader("1. Franja Celeste y Tabla Gaia TAP")
        cg1, cg2, cg3, cg4, cg5 = st.columns(5)
        g_ra_min = cg1.number_input("RA mínima (°)", min_value=0.0, max_value=359.9, value=100.0, step=1.0)
        g_ra_max = cg2.number_input("RA máxima (°)", min_value=0.1, max_value=360.0, value=105.0, step=1.0)
        g_dec_min = cg3.number_input("Dec mínima (°)", min_value=-90.0, max_value=89.0, value=-90.0, step=5.0)
        g_dec_max = cg4.number_input("Dec máxima (°)", min_value=-89.0, max_value=90.0, value=90.0, step=5.0)
        g_limit = cg5.number_input("Límite lote (TOP)", min_value=50, max_value=5000, value=500, step=100)

        table_choice = st.selectbox(
            "Tabla Gaia TAP",
            [
                "Automático (DR4 → fallback DR3)",
                "gaiadr4.gaia_source",
                "gaiadr3.gaia_source",
            ],
        )
        pref_table = None if table_choice.startswith("Automático") else table_choice

        st.subheader("2. Filtros Astrométricos y Detector de Anomalías")
        cf1, cf2, cf3, cf4 = st.columns(4)
        g_mag_min = cf1.number_input("Gmag mínimo", min_value=4.0, max_value=19.0, value=float(def_gmin), step=0.5, key=f"gmin_{preset_gaia}")
        g_mag_max = cf2.number_input("Gmag máximo", min_value=4.0, max_value=19.0, value=float(def_gmax), step=0.5, key=f"gmax_{preset_gaia}")
        g_ruwe_min = cf3.number_input("RUWE mínimo", min_value=1.0, max_value=20.0, value=float(def_rmin), step=0.2, key=f"rmin_{preset_gaia}")
        g_ruwe_max = cf4.number_input("RUWE máximo", min_value=1.5, max_value=50.0, value=float(def_rmax), step=0.5, key=f"rmax_{preset_gaia}")

        cf5, cf6, cf7 = st.columns(3)
        g_psnr = cf5.number_input("Parallax / Error mín.", min_value=2.0, max_value=100.0, value=float(def_psnr), step=1.0, key=f"psnr_{preset_gaia}")
        g_esig = cf6.number_input("Excess Noise Sig mín.", min_value=0.0, max_value=50.0, value=float(def_esig), step=0.5, key=f"esig_{preset_gaia}")
        g_cont_pct = cf7.slider("Porcentaje anomalías IsolationForest (%)", min_value=1.0, max_value=15.0, value=float(def_cont), step=0.5, key=f"gcont_{preset_gaia}")

        if g_ra_min >= g_ra_max or g_dec_min >= g_dec_max or g_mag_min >= g_mag_max or g_ruwe_min >= g_ruwe_max:
            st.error("Verificá que todos los valores mínimos sean estrictamente menores que sus máximos.")
        else:
            if st.button("[RUN] Lanzar busqueda manual Gaia", type="primary", width="stretch"):
                from pipelines.gaia_scanner import scan_gaia_strip

                prog_bar = st.progress(0.0)
                status_box = st.empty()

                def _gaia_cb(frac: float, msg: str) -> None:
                    prog_bar.progress(min(1.0, max(0.0, float(frac))))
                    status_box.info(msg)

                with st.spinner("Ejecutando escaneo Gaia personalizado..."):
                    res_g = scan_gaia_strip(
                        ra_min=float(g_ra_min),
                        ra_max=float(g_ra_max),
                        limit=int(g_limit),
                        dec_min=float(g_dec_min),
                        dec_max=float(g_dec_max),
                        parallax_snr_min=float(g_psnr),
                        gmag_min=float(g_mag_min),
                        gmag_max=float(g_mag_max),
                        ruwe_min=float(g_ruwe_min),
                        ruwe_max=float(g_ruwe_max),
                        excess_noise_sig_min=float(g_esig),
                        contamination=float(g_cont_pct / 100.0),
                        preferred_table=pref_table,
                        progress_callback=_gaia_cb,
                    )

                prog_bar.progress(1.0)
                st.success(f"Búsqueda manual Gaia finalizada (tabla: `{res_g.get('table_used')}`).")
                rg1, rg2, rg3, rg4, rg5 = st.columns(5)
                rg1.metric("Recibidas", res_g.get("fetched", 0))
                rg2.metric("Procesadas", res_g.get("processed", 0))
                rg3.metric("Anomalías aisladas", res_g.get("anomalies_detected", 0))
                rg4.metric("Nuevos candidatos", res_g.get("candidates", 0))
                rg5.metric("Conocidos / Errores", f"{res_g.get('known_objects', 0)} / {res_g.get('errors', 0)}")
                st.info("Pasa a la pestana [1] Inspeccion de Candidatos para revisar las anomalias en el Diagrama H-R.")

