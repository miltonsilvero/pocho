#!/usr/bin/env python3
"""Interfaz de Terminal Interactiva (TUI) para Pocho (Textual + Rich + plotext, cero emojis)."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import random
import re
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path
from typing import Any, Optional

import plotext as plt_term
from rich.text import Text
from textual import on
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Container, Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import (
    Button,
    DataTable,
    Input,
    Label,
    Markdown,
    RichLog,
    Select,
    Static,
    TabbedContent,
    TabPane,
)

import config
import db
from ml import learner, pu_learner
from utils.net import build_external_links, ra_dec_to_sexagesimal

SHORT_TYPE = {
    "exoplanet_candidate": "EXOP",
    "single_transit_candidate": "SINGL",
    "eclipsing_binary": "EBIN",
    "variable_star": "VAR",
    "astrometric_anomaly": "ANOM",
    "morphological_anomaly": "MORPH",
}


def _ascii_bar(ratio: float, width: int = 24) -> str:
    r = min(1.0, max(0.0, float(ratio)))
    filled = int(round(r * width))
    return "[" + ("#" * filled) + ("-" * (width - filled)) + f"] {r * 100:5.1f}%"


def _clean_xy_pairs(xs: Any, ys: Any) -> tuple[list[float], list[float]]:
    """Filtra pares (x, y) finitos para evitar fallos en plotext."""
    out_x: list[float] = []
    out_y: list[float] = []
    if not xs or not ys:
        return out_x, out_y
    for xv, yv in zip(xs, ys):
        try:
            fx = float(xv)
            fy = float(yv)
        except (TypeError, ValueError):
            continue
        if fx == fx and fy == fy and abs(fx) != float("inf") and abs(fy) != float("inf"):
            out_x.append(fx)
            out_y.append(fy)
    return out_x, out_y


def _build_plotext_ascii(cand: dict[str, Any], width: int = 72, height: int = 16) -> Text:
    """Genera grafico ASCII/Braille integrado en terminal usando plotext (compatible 5.x y 6.x)."""
    plot_w = max(34, int(width))
    plot_h = max(9, int(height))
    use_v6 = not hasattr(plt_term, "clf") and hasattr(plt_term, "figure")

    if use_v6:
        fig = plt_term.figure
        fig.clear()
        fig.plot_size(plot_w, plot_h)
        fig.theme("dark")

        def _add_series(xs: Any, ys: Any, color: str, marker: str, label: str, line: bool = False) -> None:
            cx, cy = _clean_xy_pairs(xs, ys)
            if not cx:
                return
            mk = plt_term.marker(marker, plt_term.pixel(foreground=color))
            sig = fig.signal(cx, cy, marker=mk)
            if line and len(cx) >= 2:
                sig.lines(True)
            if label:
                sig.label(label)
            fig.draw(sig)

        def _reverse_y() -> None:
            fig.ruler(axis=1).direction(-1)

        def _set_meta(title: str, xlabel: str, ylabel: str) -> None:
            fig.title(title)
            fig.label(xlabel, axis=0)
            fig.label(ylabel, axis=1)

        def _render() -> str:
            return str(fig.build())
    else:
        plt_term.clf()
        plt_term.plotsize(plot_w, plot_h)
        plt_term.canvas_color("default")
        plt_term.axes_color("default")
        plt_term.ticks_color("white")

        def _add_series(xs: Any, ys: Any, color: str, marker: str, label: str, line: bool = False) -> None:
            cx, cy = _clean_xy_pairs(xs, ys)
            if not cx:
                return
            if line and len(cx) >= 2:
                plt_term.plot(cx, cy, color=color, marker=marker, label=label)
            else:
                plt_term.scatter(cx, cy, color=color, marker=marker, label=label)

        def _reverse_y() -> None:
            plt_term.yreverse(True)

        def _set_meta(title: str, xlabel: str, ylabel: str) -> None:
            plt_term.title(title)
            plt_term.xlabel(xlabel)
            plt_term.ylabel(ylabel)

        def _render() -> str:
            return str(plt_term.build())

    src = cand["source"]
    pd_data = cand.get("plot_data", {}) or {}

    if src == "GAIA":
        bg_x = pd_data.get("bg_bp_rp", [])
        bg_y = pd_data.get("bg_abs_mag_g", [])
        cx = pd_data.get("cand_bp_rp")
        cy = pd_data.get("cand_abs_mag_g")
        if bg_x and bg_y:
            _add_series(bg_x, bg_y, color="gray", marker="dot", label="BG(400)", line=False)
        if cx is not None and cy is not None:
            _add_series([cx], [cy], color="red", marker="x", label="TARGET", line=False)
        _reverse_y()
        _set_meta(
            f"H-R DIAGRAM ({pd_data.get('gaia_table', 'GAIA')})",
            "BP - RP [mag]",
            "M_G [mag]",
        )
    else:
        dw = pd_data.get("discord_window") or {}
        raw_t = pd_data.get("raw_time", [])
        raw_f = pd_data.get("raw_flux", [])
        fp = pd_data.get("folded_phase", [])
        ff = pd_data.get("folded_flux", [])
        bp = pd_data.get("binned_phase", [])
        bf = pd_data.get("binned_flux", [])

        # En Plan C o cuando hay ventana discord, mostrar curva completa resaltando discord/motif
        if src == "TESS_MULTIVIEW" or (dw.get("time") and dw.get("flux")):
            if raw_t and raw_f:
                step = max(1, len(raw_t) // 350)
                _add_series(raw_t[::step], raw_f[::step], color="cyan", marker="braille", label="FLUX", line=False)
            if dw.get("time") and dw.get("flux"):
                _add_series(dw["time"], dw["flux"], color="red", marker="braille", label="DISCORD", line=True)
            _set_meta(f"LIGHT CURVE + DISCORD ({cand['target_id']})", "Time [BTJD]", "Flux")
        elif src == "EXOPLANET" and fp and ff:
            _add_series(fp, ff, color="cyan", marker="braille", label="TRANSIT", line=False)
            if bp and bf:
                _add_series(bp, bf, color="red", marker="braille", label="BINNED", line=True)
            p_val = cand.get("period_days")
            phys = pd_data.get("planet_physics") or {}
            morph = pd_data.get("morphology") or {}
            p_str = f"P={p_val:.4f}d" if p_val else "P=N/A"
            rp_s = f"Rp={phys.get('rp_rearth')}Re" if phys.get("rp_rearth") else ""
            snr_s = f"SNR={morph.get('transit_snr')}" if morph.get("transit_snr") else ""
            _set_meta(f"EXOPLANET TRANSIT ({p_str} {rp_s} {snr_s})".strip(), "Phase [-0.15, 0.15]", "Norm Flux")
        elif fp and ff:
            _add_series(fp, ff, color="gray", marker="braille", label="FOLDED", line=False)
            if bp and bf:
                _add_series(bp, bf, color="red", marker="braille", label="BINNED", line=True)
            p_val = cand.get("period_days")
            p_str = f"P={p_val:.4f}d" if p_val else "P=N/A"
            _set_meta(f"PHASE-FOLDED ({p_str})", "Phase [-0.5, 0.5]", "Flux")
        elif raw_t and raw_f:
            step = max(1, len(raw_t) // 350)
            _add_series(raw_t[::step], raw_f[::step], color="cyan", marker="braille", label="FLUX", line=True)
            _set_meta(f"LIGHT CURVE ({cand['target_id']})", "Time", "Flux")
        else:
            _set_meta(f"NO PLOT DATA ({cand['target_id']})", "Time", "Flux")

    rendered = _render()
    txt = Text.from_ansi(rendered)
    txt.no_wrap = True
    txt.overflow = "crop"
    return txt


def export_confirmed_reports(db_path: Path | str = config.DB_PATH) -> tuple[int, Path, Path]:
    """Exporta todos los CONFIRMED_* a data/report_confirmed.csv y data/report_submission.md (sin emojis)."""
    confirmed = db.get_candidates(user_status="CONFIRMED_ALL", order_by="final_score", db_path=db_path)
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = config.DATA_DIR / "report_confirmed.csv"
    md_path = config.DATA_DIR / "report_submission.md"

    fieldnames = [
        "target_id",
        "source",
        "user_status",
        "signal_type",
        "ra_deg",
        "dec_deg",
        "ra_sexagesimal",
        "dec_sexagesimal",
        "mag",
        "period_days",
        "t0_bjd",
        "depth_or_amp",
        "heuristic_score",
        "ml_score",
        "final_score",
        "user_notes",
        "reviewed_at",
    ]

    md_lines = [
        "# POCHO -- CONFIRMED CANDIDATES SUBMISSION REPORT",
        "",
        f"Total confirmed targets: {len(confirmed)}",
        "",
    ]

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for c in confirmed:
            ra = float(c["ra"])
            dec = float(c["dec"])
            ra_sex, dec_sex = ra_dec_to_sexagesimal(ra, dec)
            links = build_external_links(c["target_id"], ra, dec, c["source"])
            writer.writerow(
                {
                    "target_id": c["target_id"],
                    "source": c["source"],
                    "user_status": c["user_status"],
                    "signal_type": c["signal_type"],
                    "ra_deg": ra,
                    "dec_deg": dec,
                    "ra_sexagesimal": ra_sex,
                    "dec_sexagesimal": dec_sex,
                    "mag": c.get("mag"),
                    "period_days": c.get("period_days"),
                    "t0_bjd": c.get("t0_bjd"),
                    "depth_or_amp": c.get("depth_or_amp"),
                    "heuristic_score": c.get("heuristic_score"),
                    "ml_score": c.get("ml_score"),
                    "final_score": c.get("final_score"),
                    "user_notes": c.get("user_notes") or "",
                    "reviewed_at": c.get("reviewed_at") or "",
                }
            )

            channel = (
                "ExoFOP-TESS (CTOI)"
                if c["user_status"] == "CONFIRMED_PLANET"
                else (
                    "VSX (AAVSO)"
                    if c["user_status"] == "CONFIRMED_VARIABLE"
                    else "RNAAS / Astrometric Follow-up"
                )
            )
            md_lines.extend(
                [
                    f"## {c['target_id']} [{c['user_status']}]",
                    f"- Source: {c['source']} | Signal Type: {c['signal_type']}",
                    f"- Target Channel: {channel}",
                    f"- Coordinates (deg): RA = {ra:.6f}, Dec = {dec:+.6f}",
                    f"- Coordinates (sexagesimal): RA = {ra_sex}, Dec = {dec_sex}",
                    f"- Magnitude: {c.get('mag')}",
                    f"- Period (days): {c.get('period_days') if c.get('period_days') is not None else 'N/A'}",
                    f"- Epoch T0 (BJD): {c.get('t0_bjd') if c.get('t0_bjd') is not None else 'N/A'}",
                    f"- Depth / Amp / RUWE: {c.get('depth_or_amp')}",
                    f"- Scores: Heuristic={c.get('heuristic_score')} | ML={c.get('ml_score')} | Final={c.get('final_score')}",
                    f"- Notes: {c.get('user_notes') or 'None'}",
                    f"- Aladin Lite: {links['Aladin Lite']}",
                    f"- ExoFOP-TESS: {links['ExoFOP-TESS']}",
                    f"- VSX: {links['VSX (AAVSO)']}",
                    f"- SIMBAD: {links['SIMBAD']}",
                    "",
                    "---",
                    "",
                ]
            )

    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    return len(confirmed), csv_path, md_path


class NotesModal(ModalScreen[Optional[str]]):
    """Modal ASCII para editar notas de un candidato."""

    DEFAULT_CSS = """
    NotesModal {
        align: center middle;
    }
    #notes_dialog {
        width: 72;
        height: 12;
        border: solid #58a6ff;
        background: #0d1117;
        padding: 1 2;
    }
    """

    def __init__(self, target_id: str, current_notes: str) -> None:
        super().__init__()
        self.target_id = target_id
        self.current_notes = current_notes

    def compose(self) -> ComposeResult:
        with Vertical(id="notes_dialog"):
            yield Label(f"[NOTES] {self.target_id}")
            yield Input(value=self.current_notes, placeholder="Enter investigator notes...", id="notes_input")
            with Horizontal():
                yield Button("Save [Enter]", id="btn_save", variant="primary")
                yield Button("Cancel [Esc]", id="btn_cancel")

    def on_mount(self) -> None:
        self.query_one("#notes_input", Input).focus()

    @on(Input.Submitted, "#notes_input")
    def _submit(self) -> None:
        self.dismiss(self.query_one("#notes_input", Input).value.strip())

    @on(Button.Pressed, "#btn_save")
    def _save(self) -> None:
        self.dismiss(self.query_one("#notes_input", Input).value.strip())

    @on(Button.Pressed, "#btn_cancel")
    def _cancel(self) -> None:
        self.dismiss(None)

    def key_escape(self) -> None:
        self.dismiss(None)


class FilterModal(ModalScreen[Optional[dict[str, str]]]):
    """Modal ASCII para cambiar fuente, estado y ordenamiento (incl. Active Learning)."""

    DEFAULT_CSS = """
    FilterModal {
        align: center middle;
    }
    #filter_dialog {
        width: 66;
        height: 18;
        border: solid #58a6ff;
        background: #0d1117;
        padding: 1 2;
    }
    """

    def __init__(self, source: str, status: str, order_by: str) -> None:
        super().__init__()
        self._source = source
        self._status = status
        self._order_by = order_by

    def compose(self) -> ComposeResult:
        with Vertical(id="filter_dialog"):
            yield Label("[FILTER / SORT CANDIDATES]")
            yield Select(
                [
                    ("Source: ALL", "ALL"),
                    ("Source: EXOPLANET (Plan A+)", "EXOPLANET"),
                    ("Source: TESS (Plan A)", "TESS"),
                    ("Source: GAIA (Plan B)", "GAIA"),
                    ("Source: TESS_MULTIVIEW (Plan C)", "TESS_MULTIVIEW"),
                ],
                value=self._source,
                id="sel_source",
            )
            yield Select(
                [
                    ("Status: PENDING", "PENDING"),
                    ("Status: ALL", "ALL"),
                    ("Status: CONFIRMED_*", "CONFIRMED_ALL"),
                    ("Status: FP_NOISE", "FP_NOISE"),
                    ("Status: FP_BINARY", "FP_BINARY"),
                    ("Status: FP_CONTAMINATION", "FP_CONTAMINATION"),
                ],
                value=self._status,
                id="sel_status",
            )
            yield Select(
                [
                    ("Sort: Highest final_score", "final_score"),
                    ("Sort: Max Uncertainty (Active Learning)", "uncertainty"),
                    ("Sort: Most Recent", "recent"),
                ],
                value=self._order_by,
                id="sel_order",
            )
            with Horizontal():
                yield Button("Apply", id="btn_apply", variant="primary")
                yield Button("Cancel", id="btn_cancel")

    @on(Button.Pressed, "#btn_apply")
    def _apply(self) -> None:
        self.dismiss(
            {
                "source": str(self.query_one("#sel_source", Select).value),
                "status": str(self.query_one("#sel_status", Select).value),
                "order_by": str(self.query_one("#sel_order", Select).value),
            }
        )

    @on(Button.Pressed, "#btn_cancel")
    def _cancel(self) -> None:
        self.dismiss(None)

    def key_escape(self) -> None:
        self.dismiss(None)


class PochoTUI(App[None]):
    """Interfaz TUI profesional de Pocho (cero emojis, bordes ASCII/box-drawing)."""

    CSS = """
    Screen {
        background: #0d1117;
        color: #c9d1d9;
    }
    #top_header {
        height: 1;
        background: #161b22;
        color: #58a6ff;
        text-style: bold;
        padding: 0 1;
    }
    #main_split {
        height: 1fr;
    }
    #queue_pane {
        width: 38;
        border: solid #30363d;
        padding: 0 1;
    }
    #detail_pane {
        width: 1fr;
        border: solid #30363d;
        padding: 0 1;
    }
    #meta_box {
        height: auto;
        border-bottom: solid #30363d;
        padding: 0 0 1 0;
    }
    #plot_box {
        height: 1fr;
        padding: 0;
        overflow: hidden hidden;
    }
    #links_box {
        height: 2;
        border-top: solid #30363d;
        color: #79c0ff;
    }
    #status_bar {
        height: 1;
        background: #161b22;
        color: #3fb950;
        padding: 0 1;
    }
    #keybind_bar {
        height: 2;
        background: #0d1117;
        border-top: solid #30363d;
        color: #8b949e;
        padding: 0 1;
    }
    #ml_content, #export_content, #manual_content, #home_content, #releases_content {
        padding: 1 2;
    }
    #home_banner {
        border: heavy #58a6ff;
        background: #161b22;
        color: #79c0ff;
        padding: 0 2;
        margin-bottom: 1;
        content-align: center middle;
        text-align: left;
    }
    #home_nav_row {
        height: 1;
        margin-bottom: 1;
    }
    .kpi_row {
        height: auto;
        margin-bottom: 1;
    }
    .kpi_card {
        width: 1fr;
        height: auto;
        background: #161b22;
        padding: 0 2;
        margin-right: 1;
    }
    .kpi_card_last {
        width: 1fr;
        height: auto;
        background: #161b22;
        padding: 0 2;
        margin-right: 0;
    }
    #kpi_stars {
        border: solid #58a6ff;
    }
    #kpi_findings {
        border: solid #3fb950;
    }
    #kpi_audit {
        border: solid #f0883e;
    }
    #kpi_ml {
        border: solid #bc8cff;
    }
    #home_methods {
        border: solid #30363d;
        background: #161b22;
        padding: 0 2;
        margin-bottom: 1;
    }
    #hallazgos_split {
        height: 1fr;
    }
    #hallazgos_list_pane {
        width: 44;
        border: solid #30363d;
        padding: 0 1;
        overflow-y: auto;
    }
    #hallazgo_status_lbl {
        color: #f0883e;
        text-style: bold;
        margin: 1 0 0 0;
    }
    .hbtn_row {
        height: 1;
        margin: 1 0 0 0;
    }
    .hbtn {
        width: 1fr;
        min-width: 8;
        margin: 0 1 0 0;
    }
    .hbtn_last {
        width: 1fr;
        min-width: 8;
        margin: 0;
    }
    #hallazgos_table {
        height: 1fr;
        min-height: 6;
        margin-top: 1;
    }
    #hallazgos_view_pane {
        width: 1fr;
        border: solid #30363d;
        padding: 0 1;
    }
    #sim3d_ascii_box {
        height: auto;
        max-height: 13;
        overflow: hidden;
        border-bottom: solid #30363d;
        padding: 0;
    }
    #finding_tech_box {
        height: auto;
        background: #161b22;
        border-bottom: solid #2b4166;
        padding: 0 1;
        color: #d6e2f5;
    }
    #hallazgo_md_scroll {
        height: 1fr;
        padding: 1 1;
    }
    .form_row {
        height: 3;
        margin-bottom: 1;
    }
    .form_input {
        width: 1fr;
        margin-right: 1;
    }
    #m_mode {
        width: 2fr;
        margin-right: 1;
    }
    #btn_launch_scan, #btn_export {
        width: 100%;
        margin: 1 0;
    }
    #scan_region_lbl {
        color: #79c0ff;
        text-style: bold;
        margin: 0 0 1 0;
    }
    #manual_log_box {
        color: #3fb950;
        text-style: bold;
        margin: 1 0 0 0;
    }
    #scan_console_log {
        height: 11;
        border: solid #58a6ff;
        background: #0d1117;
        padding: 0 1;
        margin: 1 0;
    }
    #scan_custom_hdr {
        color: #8b949e;
        margin-top: 1;
    }
    """

    BINDINGS = [
        Binding("1", "tab_home", "[1] Home", show=False),
        Binding("2", "tab_audit", "[2] Audit", show=False),
        Binding("3", "tab_findings", "[3] Findings", show=False),
        Binding("4", "tab_ml", "[4] ML", show=False),
        Binding("5", "tab_manual", "[5] Manual", show=False),
        Binding("6", "tab_export", "[6] Export", show=False),
        Binding("7", "tab_releases", "[7] Releases", show=False),
        Binding("u", "run_full_audit", "Run Audit", show=False),
        Binding("U", "run_audit_all", "Audit All", show=False),
        Binding("g", "popout_hd_graph", "HD Graph", show=False),
        Binding("m", "toggle_ascii_3d", "ASCII 3D", show=False),
        Binding("M", "popout_3d_sim", "3D Window", show=False),
        Binding("p", "label_planet", "Planet", show=False),
        Binding("v", "label_variable", "Variable", show=False),
        Binding("a", "label_anomaly", "Anomaly", show=False),
        Binding("n", "label_fp_noise", "FP:Noise", show=False),
        Binding("b", "label_fp_binary", "FP:Binary", show=False),
        Binding("c", "label_fp_contam", "FP:Contam", show=False),
        Binding("x", "label_fp_other", "FP:Other", show=False),
        Binding("o", "edit_notes", "Notes", show=False),
        Binding("r", "retrain_ml", "Retrain", show=False),
        Binding("f", "open_filter", "Filter", show=False),
        Binding("e", "export_reports", "Export", show=False),
        Binding("A", "open_aladin", "Aladin", show=False),
        Binding("E", "open_exofop", "ExoFOP", show=False),
        Binding("V", "open_vsx", "VSX", show=False),
        Binding("S", "open_simbad", "SIMBAD", show=False),
        Binding("q", "quit", "Quit", show=False),
    ]

    def __init__(self, db_path: Path | str = config.DB_PATH) -> None:
        super().__init__()
        self.db_path = Path(db_path)
        db.init_db(self.db_path)
        self.filter_source = "ALL"
        self.filter_status = "PENDING"
        self.order_by = "final_score"
        self.candidates: list[dict[str, Any]] = []
        self.selected_cand: Optional[dict[str, Any]] = None
        self.hallazgo_files: list[Path] = []
        self.hallazgo_status_filter: str = "ALL"
        self.hallazgo_category_filter: str = "ALL"
        self.selected_hallazgo: Optional[Path] = None
        self.sim3d_enabled: bool = True
        self.sim3d_phase: float = 0.0
        self.sim3d_model_override: Optional[str] = None
        self.sim3d_adaptive_spec: Optional[dict[str, Any]] = None
        self._scan_running = False
        self._audit_running = False
        self._region_idx = random.randrange(len(config.SKY_PRESET_REGIONS))

    def compose(self) -> ComposeResult:
        yield Static("", id="top_header", markup=False)
        with TabbedContent(id="tabs"):
            with TabPane("[1] HOME", id="tab_home"):
                with VerticalScroll(id="home_content"):
                    yield Static("", id="home_banner", markup=False)
                    with Horizontal(id="home_nav_row"):
                        yield Button("Audit (2)", id="btn_go_audit", variant="warning", classes="hbtn", compact=True)
                        yield Button("Findings (3)", id="btn_go_findings", variant="success", classes="hbtn", compact=True)
                        yield Button("ML (4)", id="btn_go_ml", variant="primary", classes="hbtn", compact=True)
                        yield Button("Scan (5)", id="btn_go_manual", classes="hbtn", compact=True)
                        yield Button("Export (6)", id="btn_go_export", classes="hbtn", compact=True)
                        yield Button("Releases (7)", id="btn_go_releases", classes="hbtn_last", compact=True)
                    with Horizontal(classes="kpi_row"):
                        yield Static("", id="kpi_stars", classes="kpi_card", markup=False)
                        yield Static("", id="kpi_findings", classes="kpi_card_last", markup=False)
                    with Horizontal(classes="kpi_row"):
                        yield Static("", id="kpi_audit", classes="kpi_card", markup=False)
                        yield Static("", id="kpi_ml", classes="kpi_card_last", markup=False)
                    yield Static("", id="home_methods", markup=False)

            with TabPane("[2] AUDIT", id="tab_audit"):
                with Horizontal(id="main_split"):
                    with Vertical(id="queue_pane"):
                        yield Label("AUDIT QUEUE (SCANS)", id="queue_title")
                        with Horizontal(classes="hbtn_row"):
                            yield Button("Auditar (u)", id="btn_run_audit", variant="success", classes="hbtn", compact=True)
                            yield Button("Filter (f)", id="btn_audit_filter", classes="hbtn_last", compact=True)
                        with Horizontal(classes="hbtn_row"):
                            yield Button("Auditar Cola Completa (U)", id="btn_run_audit_all", variant="warning", classes="hbtn_last", compact=True)
                        yield DataTable(id="cand_table", cursor_type="row")
                    with Vertical(id="detail_pane"):
                        yield Static("[INFO] Select a scanned target to inspect, audit [u], or audit full queue [U].", id="meta_box")
                        yield Static("", id="plot_box")
                        yield Static("ACTIONS: [u] Audit Sel  [U] Audit Cola  [g] HD  [M] 3D  |  LINKS: [A] Aladin [E] ExoFOP [V] VSX [S] SIMBAD", id="links_box")

            with TabPane("[3] FINDINGS", id="tab_findings"):
                with Horizontal(id="hallazgos_split"):
                    with Vertical(id="hallazgos_list_pane"):
                        yield Label("FINDINGS (AUDITED)")
                        yield Select(
                            [
                                ("Estado: ALL", "ALL"),
                                ("Estado: SIN VERIFICAR", "SIN_VERIFICAR"),
                                ("Estado: EN REVISION", "EN_REVISION"),
                                ("Estado: CONFIRMADO", "CONFIRMADO"),
                                ("Estado: DESESTIMADO", "DESESTIMADO"),
                            ],
                            value="ALL",
                            id="sel_hallazgo_status_filter",
                        )
                        yield Select(
                            [
                                ("Categoria: ALL", "ALL"),
                                ("Cat: Exoplaneta Candidato", "EXOPLANETA_CANDIDATO"),
                                ("Cat: Estrella Variable", "ESTRELLA_VARIABLE"),
                                ("Cat: Sistema Estelar", "SISTEMA_ESTELAR"),
                                ("Cat: Objeto Compacto", "OBJETO_COMPACTO_CANDIDATO"),
                            ],
                            value="ALL",
                            id="sel_hallazgo_category_filter",
                        )
                        yield Label("ESTADO: [SIN_VERIFICAR]", id="hallazgo_status_lbl", markup=False)
                        with Horizontal(classes="hbtn_row"):
                            yield Button("Sin Verificar", id="btn_hstat_unv", classes="hbtn", compact=True)
                            yield Button("En Revision", id="btn_hstat_rev", variant="warning", classes="hbtn_last", compact=True)
                        with Horizontal(classes="hbtn_row"):
                            yield Button("Confirmado", id="btn_hstat_conf", variant="success", classes="hbtn", compact=True)
                            yield Button("Desestimado", id="btn_hstat_desc", variant="error", classes="hbtn_last", compact=True)
                        with Horizontal(classes="hbtn_row"):
                            yield Button("Refresh", id="btn_refresh_hallazgos", classes="hbtn", compact=True)
                            yield Button("Deep Vet", id="btn_hallazgo_vet", classes="hbtn_last", compact=True)
                        with Horizontal(classes="hbtn_row"):
                            yield Button("Export VSX", id="btn_export_vsx", variant="success", classes="hbtn", compact=True)
                            yield Button("Skydex Pkg Local", id="btn_export_skydex", variant="primary", classes="hbtn_last", compact=True)
                        yield DataTable(id="hallazgos_table", cursor_type="row")
                    with Vertical(id="hallazgos_view_pane"):
                        with Horizontal(classes="hbtn_row"):
                            yield Button("Ver 3D Animado + Imagen Real [M]", id="btn_fview_3dwin", variant="primary", classes="hbtn_last", compact=True)
                        yield Static("", id="sim3d_ascii_box")
                        yield Static("", id="finding_tech_box", markup=False)
                        with VerticalScroll(id="hallazgo_md_scroll"):
                            yield Markdown("[INFO] No hay archivos .md en findings/ todavia.", id="hallazgo_md")

            with TabPane("[4] ML & LEARNING", id="tab_ml"):
                with VerticalScroll(id="ml_content"):
                    yield Static("", id="ml_summary_box")
                    yield DataTable(id="runs_table")
                    yield Static("", id="ml_imp_box")

            with TabPane("[5] SCAN", id="tab_manual"):
                with VerticalScroll(id="manual_content"):
                    yield Label("[QUICK SCAN] Un clic escanea una region limpia |b| > 35 deg y envia candidatos a [2] AUDIT:")
                    yield Label("", id="scan_region_lbl", markup=False)
                    with Horizontal(classes="hbtn_row"):
                        yield Button("Plan B+: Deep-Gaia Cone (Estrellas)", id="btn_preset_deep_gaia", variant="success", classes="hbtn", compact=True)
                        yield Button("Plan A+: Exoplanet Hunter (TESS+Gaia)", id="btn_preset_exoplanet", variant="warning", classes="hbtn_last", compact=True)
                    with Horizontal(classes="hbtn_row"):
                        yield Button("Plan C: TESS Multi-View + PU", id="btn_preset_multiview", variant="primary", classes="hbtn", compact=True)
                        yield Button("Plan A: TESS Classic (BLS+LS)", id="btn_preset_tess", classes="hbtn", compact=True)
                        yield Button("Plan B: Gaia DR4 Strip", id="btn_preset_gaia", classes="hbtn_last", compact=True)
                    with Horizontal(classes="hbtn_row"):
                        yield Button("Rotar Region Auto", id="btn_rotate_region", classes="hbtn", compact=True)
                        yield Button("Ir a [2] AUDIT", id="btn_scan_go_audit", variant="warning", classes="hbtn", compact=True)
                        yield Button("Limpiar Consola", id="btn_scan_clear_log", classes="hbtn_last", compact=True)
                    yield Static("[IDLE] Listo. Elegi un Plan arriba para iniciar un escaneo automatico.", id="manual_log_box", markup=False)
                    yield RichLog(id="scan_console_log", highlight=False, markup=False)
                    yield Label("--- PARAMETROS AVANZADOS / ESCANEO MANUAL (OPCIONAL) ---", id="scan_custom_hdr")
                    with Horizontal(classes="form_row"):
                        yield Select(
                            [
                                ("Plan B+: Gaia Deep Cone", "deep-gaia"),
                                ("Plan A+: Exoplanet Hunter (TESS+Gaia)", "exoplanet-deep"),
                                ("Plan C: TESS Multi-View + RRF", "multiview"),
                                ("Plan A: TESS Classic", "tess"),
                                ("Plan B: Gaia DR4 Strip", "gaia"),
                            ],
                            value="deep-gaia",
                            id="m_mode",
                        )
                        yield Input(value="12.0", placeholder="Radius deg", id="m_radius", classes="form_input")
                        yield Input(value="2500", placeholder="Limit", id="m_limit", classes="form_input")
                    with Horizontal(classes="form_row"):
                        yield Input(value="45.0", placeholder="RA / RA_min (deg)", id="m_ra", classes="form_input")
                        yield Input(value="-35.0", placeholder="Dec / RA_max (deg)", id="m_dec_or_ramax", classes="form_input")
                        yield Input(value="9.0", placeholder="Mag min", id="m_mag_min", classes="form_input")
                        yield Input(value="13.5", placeholder="Mag max", id="m_mag_max", classes="form_input")
                    with Horizontal(classes="form_row"):
                        yield Input(value="2.0", placeholder="Max contratio / RUWE min", id="m_p1", classes="form_input")
                        yield Input(value="15.0", placeholder="BLS SDE min / RUWE max", id="m_p2", classes="form_input")
                        yield Input(
                            value="ALL",
                            placeholder="Categories CSV or ALL",
                            id="m_cats",
                            classes="form_input",
                        )
                    yield Button("LAUNCH CUSTOM SCAN", id="btn_launch_scan", variant="primary", compact=True)

            with TabPane("[6] EXPORT REPORTS", id="tab_export"):
                with VerticalScroll(id="export_content"):
                    yield Label("CONFIRMED FINDINGS / CANDIDATES (press [e] or click Export to write CSV + MD)")
                    yield Button("Export to data/report_confirmed.csv & data/report_submission.md [e]", id="btn_export", variant="primary")
                    yield DataTable(id="confirmed_table")
                    yield Static("", id="export_status_box")

            with TabPane("[7] RELEASES", id="tab_releases"):
                with VerticalScroll(id="releases_content"):
                    yield Button("Refresh RELEASES.md", id="btn_refresh_releases", compact=True)
                    yield Markdown("[INFO] Cargando RELEASES.md...", id="releases_md")

        yield Static("[OK] Pocho TUI ready.", id="status_bar", markup=False)
        yield Static(
            "[u] Audit->Findings  [g] HD  [m] ASCII 3D  [M] 3D Win  [p/v/a] Confirm  [n/b/c/x] FP  [r] Retrain\n"
            "[1]Home [2]Audit [3]Findings [4]ML [5]Scan [6]Export [7]Releases  [f]Filter [o]Notes [q]Quit",
            id="keybind_bar",
        )

    def on_mount(self) -> None:
        table = self.query_one("#cand_table", DataTable)
        table.add_columns("TARGET", "SCORE", "TYPE")

        runs_table = self.query_one("#runs_table", DataTable)
        runs_table.add_columns("RUN", "SOURCE", "TRAINED_AT", "N", "+/-", "AUC", "PREC", "REC")

        conf_table = self.query_one("#confirmed_table", DataTable)
        conf_table.add_columns("TARGET", "SRC", "STATUS", "TYPE", "RA", "DEC", "PER", "SCORE")

        hal_table = self.query_one("#hallazgos_table", DataTable)
        hal_table.add_columns("EST", "CAT", "OBJETO")

        self.refresh_all()
        self._update_scan_region_label()
        self._scan_log("[READY] Consola de escaneo Pocho v" + config.APP_VERSION + " lista. Elegi Plan B+, Plan A+ (Exoplanetas), Plan C, Plan A o Plan B.")
        self.set_interval(0.16, self._tick_3d_anim)

    def _set_status(self, msg: str) -> None:
        self.query_one("#status_bar", Static).update(msg)

    def _refresh_header(self) -> None:
        pending_count = len(
            db.get_candidates(
                source=self.filter_source,
                user_status="PENDING",
                exclude_in_findings=True,
                db_path=self.db_path,
            )
        )
        cs_tess = learner.get_cold_start_status("TESS", db_path=self.db_path)
        cs_gaia = learner.get_cold_start_status("GAIA", db_path=self.db_path)
        pu_st = pu_learner.get_pu_status(db_path=self.db_path)
        ml_ready = cs_tess["model_exists"] or cs_gaia["model_exists"] or pu_st["model_exists"]
        ml_badge = "READY" if ml_ready else "COLD-START"
        header = (
            f"POCHO v{config.APP_VERSION} --- [SOURCE: {self.filter_source}] [STATUS: {self.filter_status}] "
            f"[SORT: {self.order_by}] [PENDING: {pending_count}] [ML: {ml_badge}]"
        )
        self.query_one("#top_header", Static).update(header)

    def _refresh_home_tab(self) -> None:
        stats = db.get_db_stats(db_path=self.db_path)
        scanned_rows = stats.get("scanned", [])
        cand_rows = stats.get("candidates", [])

        total_scanned = sum(int(r["n"]) for r in scanned_rows)
        by_src: dict[str, int] = {}
        by_outcome: dict[str, int] = {}
        for r in scanned_rows:
            s = str(r["source"])
            o = str(r["outcome"])
            n = int(r["n"])
            by_src[s] = by_src.get(s, 0) + n
            by_outcome[o] = by_outcome.get(o, 0) + n

        pending_n = len(db.get_candidates(user_status="PENDING", exclude_in_findings=True, db_path=self.db_path))
        conf_n = sum(int(r["n"]) for r in cand_rows if str(r["user_status"]).startswith("CONFIRMED_"))
        fp_n = sum(int(r["n"]) for r in cand_rows if str(r["user_status"]).startswith("FP_"))
        total_cands = sum(int(r["n"]) for r in cand_rows)

        # Findings counts
        f_files = sorted(config.FINDINGS_DIR.glob("*.md"), key=lambda p: p.name, reverse=True) if config.FINDINGS_DIR.exists() else []
        f_map = db.get_all_hallazgo_statuses(db_path=self.db_path)
        f_counts = {"SIN_VERIFICAR": 0, "EN_REVISION": 0, "CONFIRMADO": 0, "DESESTIMADO": 0}
        for fp in f_files:
            st = f_map.get(fp.name, "SIN_VERIFICAR")
            f_counts[st] = f_counts.get(st, 0) + 1

        # Disk usage across data/ + models/ + logs/
        total_bytes = 0
        for d in (config.DATA_DIR, config.MODELS_DIR, config.LOGS_DIR):
            if d.exists():
                for item in d.rglob("*"):
                    if item.is_file():
                        total_bytes += item.stat().st_size
        disk_mb = total_bytes / (1024 * 1024)

        # Latest ML metrics
        lr_gaia = db.get_latest_model_run("GAIA", db_path=self.db_path)
        lr_exo = db.get_latest_model_run("EXOPLANET", db_path=self.db_path)
        lr_tess = db.get_latest_model_run("TESS", db_path=self.db_path)
        lr_pu = db.get_latest_model_run("TESS_MULTIVIEW", db_path=self.db_path)
        pu_st = pu_learner.get_pu_status(db_path=self.db_path)
        exo_cs = learner.get_cold_start_status("EXOPLANET", db_path=self.db_path)

        # Taxonomy breakdown across findings
        f_meta = db.get_all_hallazgo_taxonomy(db_path=self.db_path) if hasattr(db, "get_all_hallazgo_taxonomy") else {}
        cat_counts: dict[str, int] = {}
        for fp in f_files:
            c_code = str((f_meta.get(fp.name) or {}).get("category") or "SISTEMA_ESTELAR")
            cat_counts[c_code] = cat_counts.get(c_code, 0) + 1
        n_exo_f = cat_counts.get("EXOPLANETA_CANDIDATO", 0)
        n_sys_f = cat_counts.get("SISTEMA_ESTELAR", 0) + cat_counts.get("ESTRELLA_VARIABLE", 0) + cat_counts.get("OBJETO_COMPACTO_CANDIDATO", 0)

        banner_lines = [
            f" ____   ___   ____ _   _  ___   | POCHO v{config.APP_VERSION} -- DISCOVERY SUITE",
            "|  _ \\ / _ \\ / ___| | | |/ _ \\  | TESS SPOC/TPF + Gaia DR4 + TLS + Bayes FPP",
            "| |_) | | | | |   | |_| | | | | | 10-Layer Vetting + LGBM/TreeSHAP + 3D Lab",
            "|  __/| |_| | |___|  _  | |_| | | Zero-FITS (<100 MB) + DOCX + MAST/IPAC DOIs",
            "|_|    \\___/ \\____|_| |_|\\___/  | [1]Home [2]Audit [3]Findings [5]Scan",
        ]
        max_bl = max(len(l) for l in banner_lines)
        banner = "\n".join(l.ljust(max_bl) for l in banner_lines)
        self.query_one("#home_banner", Static).update(banner)

        kpi_stars = "\n".join(
            [
                "=== STARS ANALYZED ===",
                f"TOTAL SCANNED : {total_scanned:,}",
                f"  Gaia DR4    : {by_src.get('GAIA', 0):,}   | Plan A+ Exo : {by_src.get('EXOPLANET', 0):,}",
                f"  TESS Classic: {by_src.get('TESS', 0):,}   | Multi-View  : {by_src.get('TESS_MULTIVIEW', 0):,}",
                f"Outcomes: no_sig={by_outcome.get('no_signal', 0)} | known={by_outcome.get('known_object', 0)} | vet_out={by_outcome.get('vetted_out', 0)}",
            ]
        )
        self.query_one("#kpi_stars", Static).update(kpi_stars)

        latest_names = ", ".join(p.stem[9:27] for p in f_files[:2]) if f_files else "(none yet)"
        kpi_findings = "\n".join(
            [
                "=== FINDINGS (findings/) ===",
                f"TOTAL FINDINGS: {len(f_files)}  (Estelares: {n_sys_f} | Exoplanetas: {n_exo_f})",
                f"  Sin Verificar: {f_counts['SIN_VERIFICAR']}   | En Revision : {f_counts['EN_REVISION']}",
                f"  Confirmado   : {f_counts['CONFIRMADO']}   | Desestimado : {f_counts['DESESTIMADO']}",
                f"Latest: {latest_names} | DOCX 1-p/finding + DOIs OK",
            ]
        )
        self.query_one("#kpi_findings", Static).update(kpi_findings)

        kpi_audit = "\n".join(
            [
                "=== AUDIT QUEUE & BATCH VETTING ===",
                f"TOTAL TARGETS : {total_cands}   (PENDING: {pending_n})",
                f"  Confirmed   : {conf_n}   | False Pos.  : {fp_n}",
                "Press [2] -> (u) Audit Selected | (U) Audit Full Queue",
                "Auto-routes Plan A+ (TPF/TLS/FPP) & Plan B+ -> NO_PRIOR_HIT.",
            ]
        )
        self.query_one("#kpi_audit", Static).update(kpi_audit)

        g_auc = f"AUC={lr_gaia['cv_roc_auc']:.3f} (N={lr_gaia['n_samples']})" if lr_gaia else "COLD-START"
        e_auc = (
            f"AUC={lr_exo['cv_roc_auc']:.3f} (N={lr_exo['n_samples']})"
            if lr_exo
            else f"COLD-START ({exo_cs['n_samples']}/{exo_cs['min_samples']})"
        )
        p_auc = f"AUC={lr_pu['cv_roc_auc']:.3f} (P={pu_st['seeds_total'] + pu_st['user_positives']})" if lr_pu else "READY"
        t_auc = f"AUC={lr_tess['cv_roc_auc']:.3f} (N={lr_tess['n_samples']})" if lr_tess else "COLD-START"
        kpi_ml = "\n".join(
            [
                "=== ML ENGINES (SHAP + GROUP-CV) & DISK ===",
                f"  GAIA Ens.   : {g_auc}",
                f"  EXO LGBM    : {e_auc}",
                f"  TESS PU/Cls : {p_auc} | {t_auc}",
                f"  Disk Budget : {disk_mb:.2f} MB / 100.0 MB (0 .fits)",
            ]
        )
        self.query_one("#kpi_ml", Static).update(kpi_ml)

        methods_txt = "\n".join(
            [
                "=== POCHO v2.6 DISCOVERY PIPELINES, VETTING LAYERS & OUTPUTS ===",
                "  [Plan A+] Exoplanet Hunter  : AWS S3 SPOC 2-min + Gaia DR4 pre-filter + Biweight (0.5/1/2d) + BLS->TLS",
                "                              | Multi-planet + Odd/Even + Eccentric Sec + T23/T14 + MOM_CENTR Centroid",
                "                              | TPF Difference Imaging + Aperture 3x3 vs 5x5 + 42\" BEB + Bayes FPP/NFPP",
                "  [Plan B+] Deep-Gaia Cone    : DR4 internal astrometry (RUWE/GOF/IPD) + RVS + same-field percentiles",
                "                              | 21 NSS/Vari tables + LAMOST DR7 + Tycho-2 + HGCA/Kervella + SIMBAD/VizieR",
                "  [Plan C]  TESS Multi-View   : STUMPY Matrix Profile + Autoencoder + IsolationForest + RRF + PU-LGBM",
                "  [Plan A/B] Classic Scans    : TESS Lomb-Scargle/BLS + Gaia DR4 Strip anomaly search",
                "  [ML]      Tabular Vetting   : LGBM + RF + LR | StratifiedGroupKFold (by star) | PR-AUC + Platt + TreeSHAP",
                "  [Outputs] Publication Ready : 60 FPS HTML5 3D Lab + 1-Page DOCX Catalog + LaTeX Macros + MAST/IPAC DOIs",
            ]
        )
        self.query_one("#home_methods", Static).update(methods_txt)

    def _refresh_releases_tab(self) -> None:
        rel_path = config.RELEASES_PATH
        if rel_path.exists():
            txt = rel_path.read_text(encoding="utf-8")
        else:
            txt = "# RELEASES\n\n[INFO] Archivo `RELEASES.md` no encontrado."
        self.query_one("#releases_md", Markdown).update(txt)

    def refresh_all(self) -> None:
        self._refresh_header()
        self._refresh_home_tab()
        self._refresh_candidate_queue()
        self._refresh_ml_tab()
        self._refresh_export_tab()
        self._refresh_hallazgos_tab()
        self._refresh_releases_tab()

    def _refresh_candidate_queue(self) -> None:
        self.candidates = db.get_candidates(
            source=self.filter_source,
            user_status=self.filter_status,
            order_by=self.order_by,
            exclude_in_findings=True,
            db_path=self.db_path,
        )
        table = self.query_one("#cand_table", DataTable)
        table.clear()
        for c in self.candidates:
            short_t = SHORT_TYPE.get(c["signal_type"], c["signal_type"][:5].upper())
            table.add_row(c["target_id"][:17], f"{c['final_score']:.2f}", short_t, key=str(c["id"]))

        if self.candidates:
            self.selected_cand = self.candidates[0]
            self._render_selected_candidate()
        else:
            self.selected_cand = None
            self.query_one("#meta_box", Static).update(
                "[INFO] No candidates match current filter. Press [f] to change filters or [4] Manual Scan."
            )
            self.query_one("#plot_box", Static).update("")

    def _render_selected_candidate(self) -> None:
        cand = self.selected_cand
        if not cand:
            return
        ra = float(cand["ra"])
        dec = float(cand["dec"])
        ra_sex, dec_sex = ra_dec_to_sexagesimal(ra, dec)
        pd_data = cand.get("plot_data", {})
        ranks = pd_data.get("ranks")

        period_str = f"{cand['period_days']:.5f} d" if cand.get("period_days") is not None else "N/A"
        ml_str = f"{cand['ml_score']:.3f}" if cand.get("ml_score") is not None else "COLD-START"
        mag_lbl = "Gmag" if cand["source"] == "GAIA" else "Tmag"
        mag_val = f"{cand['mag']:.2f}" if cand.get("mag") is not None else "N/A"

        lines = [
            f"TARGET: {cand['target_id']}  [{cand['source']}]  STATUS: [{cand['user_status']}]  SCORE: {cand['final_score']:.3f} (H: {cand['heuristic_score']:.3f} | ML: {ml_str})",
            f"RA: {ra:.5f} ({ra_sex})   DEC: {dec:+.5f} ({dec_sex})   {mag_lbl}: {mag_val}",
            f"TYPE: {cand['signal_type']}   PERIOD: {period_str}   DEPTH/RUWE: {cand.get('depth_or_amp')}",
        ]
        if cand["source"] == "EXOPLANET":
            phys = pd_data.get("planet_physics") or {}
            morph = pd_data.get("morphology") or {}
            sm = pd_data.get("star_meta") or {}
            lines.append(
                f"EXOPLANET -> Rp={phys.get('rp_rearth')} Re ({phys.get('rp_rjup')} Rj) | depth={morph.get('depth_ppm')} ppm | "
                f"SNR={morph.get('transit_snr')} | {morph.get('shape_class')} | Odd/Even={morph.get('odd_even_sigma')}s | "
                f"Teq={phys.get('teq_k')}K | RUWE={sm.get('gaia_ruwe')}"
            )
        if ranks:
            lines.append(
                f"RANKS -> PHYS: #{ranks['physical']} | MORPH: #{ranks['morph']} | STRUCT: #{ranks['struct']}   "
                f"(z_disc={pd_data.get('z_discord', 0):.2f} | z_mot={pd_data.get('z_motif', 0):.2f})"
            )
        if cand.get("user_notes"):
            lines.append(f"NOTES: {cand['user_notes']}")

        self.query_one("#meta_box", Static).update("\n".join(lines))

        try:
            plot_widget = self.query_one("#plot_box", Static)
            avail_w = plot_widget.content_size.width if plot_widget.content_size.width > 10 else max(38, self.size.width - 50)
            avail_h = plot_widget.content_size.height if plot_widget.content_size.height > 6 else max(10, self.size.height - 20)
            plot_w = max(36, min(68, avail_w - 4))
            plot_h = max(9, min(14, avail_h - 2))
            ascii_plot = _build_plotext_ascii(cand, width=plot_w, height=plot_h)
            plot_widget.update(ascii_plot)
        except Exception as exc:
            self.query_one("#plot_box", Static).update(f"[WARN] Plot render error: {exc}")

        links = build_external_links(cand["target_id"], ra, dec, cand["source"])
        self.query_one("#links_box", Static).update(
            f"LINKS (Shift+Key): [A] Aladin  [E] ExoFOP  [V] VSX  [S] SIMBAD | {links['Aladin Lite'][:58]}..."
        )

    def _refresh_ml_tab(self) -> None:
        cs_t = learner.get_cold_start_status("TESS", db_path=self.db_path)
        cs_e = learner.get_cold_start_status("EXOPLANET", db_path=self.db_path)
        cs_g = learner.get_cold_start_status("GAIA", db_path=self.db_path)
        pu = pu_learner.get_pu_status(db_path=self.db_path)

        lines = [
            "=== COLD-START & PU LEARNING STATUS (press [r] to retrain all models) ===",
            "",
            f"PLAN A+ (EXOPLANET): {_ascii_bar(cs_e['n_samples'] / max(1, cs_e['min_samples']))}  "
            f"n={cs_e['n_samples']}/{cs_e['min_samples']} (+{cs_e['n_positives']}/-{cs_e['n_negatives']}) "
            f"[{'READY' if cs_e['ready'] else 'COLD-START'}]",
            f"PLAN A (TESS)      : {_ascii_bar(cs_t['n_samples'] / max(1, cs_t['min_samples']))}  "
            f"n={cs_t['n_samples']}/{cs_t['min_samples']} (+{cs_t['n_positives']}/-{cs_t['n_negatives']}) "
            f"[{'READY' if cs_t['ready'] else 'COLD-START'}]",
            f"PLAN B (GAIA)      : {_ascii_bar(cs_g['n_samples'] / max(1, cs_g['min_samples']))}  "
            f"n={cs_g['n_samples']}/{cs_g['min_samples']} (+{cs_g['n_positives']}/-{cs_g['n_negatives']}) "
            f"[{'READY' if cs_g['ready'] else 'COLD-START'}]",
            f"PLAN C (MULTIVIEW) : PU Seeds={pu['seeds_total']} (TOI={pu['seeds_toi']}, VSX={pu['seeds_vsx']}) | "
            f"User(+{pu['user_positives']}/-{pu['user_negatives']}) | U_pool={pu['unlabeled_pool']} "
            f"[{'READY' if pu['ready'] else 'NEED BOOTSTRAP'}]",
            "",
            "=== MODEL TRAINING HISTORY (model_runs) ===",
        ]
        self.query_one("#ml_summary_box", Static).update("\n".join(lines))

        runs_table = self.query_one("#runs_table", DataTable)
        runs_table.clear()
        for r in reversed(db.get_model_runs(db_path=self.db_path)):
            runs_table.add_row(
                str(r["id"]),
                r["source"],
                str(r["trained_at"])[:19],
                str(r["n_samples"]),
                f"+{r['n_positives']}/-{r['n_negatives']}",
                f"{r['cv_roc_auc']:.3f}" if r.get("cv_roc_auc") is not None else "N/A",
                f"{r['cv_precision']:.3f}" if r.get("cv_precision") is not None else "N/A",
                f"{r['cv_recall']:.3f}" if r.get("cv_recall") is not None else "N/A",
            )

        imp_lines = ["", "=== TOP 8 FEATURE IMPORTANCES ==="]
        for label, items in (
            ("TESS (RF)", learner.get_feature_importances("TESS", top_k=8)),
            ("GAIA (RF)", learner.get_feature_importances("GAIA", top_k=8)),
            ("TESS_MULTIVIEW (PU LightGBM)", pu_learner.get_pu_feature_importances(top_k=8)),
        ):
            imp_lines.append(f"\n[{label}]")
            if not items:
                imp_lines.append("  (No trained model yet)")
            else:
                max_v = max(v for _, v in items) or 1.0
                for fname, val in items:
                    bar = "#" * max(1, int(round((val / max_v) * 28)))
                    imp_lines.append(f"  {fname:<28s} {bar:<28s} {val:.4f}")
        self.query_one("#ml_imp_box", Static).update("\n".join(imp_lines))

    def _refresh_export_tab(self) -> None:
        conf_table = self.query_one("#confirmed_table", DataTable)
        conf_table.clear()
        confirmed = db.get_candidates(user_status="CONFIRMED_ALL", order_by="final_score", db_path=self.db_path)
        for c in confirmed:
            p_str = f"{c['period_days']:.4f}" if c.get("period_days") is not None else "N/A"
            conf_table.add_row(
                c["target_id"],
                c["source"],
                c["user_status"],
                SHORT_TYPE.get(c["signal_type"], c["signal_type"]),
                f"{c['ra']:.4f}",
                f"{c['dec']:+.4f}",
                p_str,
                f"{c['final_score']:.3f}",
            )

    def _refresh_hallazgos_tab(self) -> None:
        hal_dir = config.FINDINGS_DIR
        hal_table = self.query_one("#hallazgos_table", DataTable)
        hal_table.clear()

        status_badge = {
            "SIN_VERIFICAR": "S/V",
            "EN_REVISION": "REV",
            "CONFIRMADO": "CONF",
            "DESESTIMADO": "DESC",
        }
        status_map = db.get_all_hallazgo_statuses(db_path=self.db_path)

        all_files = (
            sorted(hal_dir.glob("*.md"), key=lambda p: p.name, reverse=True)
            if hal_dir.exists()
            else []
        )

        from utils.taxonomy import classify_celestial_taxonomy

        tax_cache = db.get_all_hallazgo_taxonomy(db_path=self.db_path)
        filtered_files: list[Path] = []
        file_tax_map: dict[str, dict[str, Any]] = {}
        for path in all_files:
            st = status_map.get(path.name, "SIN_VERIFICAR")
            if self.hallazgo_status_filter != "ALL" and st != self.hallazgo_status_filter:
                continue
            tx = tax_cache.get(path.name)
            if not tx:
                htxt = path.read_text(encoding="utf-8", errors="ignore")
                out_d = self._find_finding_output_dir(path)
                aud = {}
                if out_d:
                    for af in ("deep_vet_audit.json", "tyc1477_audit.json"):
                        if (out_d / af).exists():
                            try:
                                aud = __import__("json").loads((out_d / af).read_text(encoding="utf-8"))
                                break
                            except Exception:
                                pass
                tx = classify_celestial_taxonomy(audit_report=aud, hallazgo_text=htxt)
                db.set_hallazgo_taxonomy(
                    path.name,
                    tx["category"],
                    tx["subcategory"],
                    tx["traits"],
                    db_path=self.db_path,
                )
            file_tax_map[path.name] = tx
            if self.hallazgo_category_filter == "ALL" or tx.get("category") == self.hallazgo_category_filter:
                filtered_files.append(path)

        self.hallazgo_files = filtered_files
        cat_short = {
            "EXOPLANETA_CANDIDATO": "EXO",
            "ESTRELLA_VARIABLE": "VAR",
            "SISTEMA_ESTELAR": "SYS",
            "OBJETO_COMPACTO_CANDIDATO": "CMP",
        }

        for idx, path in enumerate(self.hallazgo_files):
            st = status_map.get(path.name, "SIN_VERIFICAR")
            tx = file_tax_map.get(path.name, {})
            c_tag = cat_short.get(tx.get("category", ""), "OBJ")
            stem = path.stem
            short_name = stem[9:] if (len(stem) > 9 and stem[:8].isdigit() and stem[8] == "_") else stem
            hal_table.add_row(status_badge.get(st, "S/V"), c_tag, short_name[:22], key=str(idx))

        if self.hallazgo_files:
            if self.selected_hallazgo not in self.hallazgo_files:
                self.selected_hallazgo = self.hallazgo_files[0]
            self._render_selected_hallazgo()
        else:
            self.selected_hallazgo = None
            self.query_one("#hallazgo_status_lbl", Label).update(f"ESTADO ({self.hallazgo_status_filter}): [VACIO]")
            self.query_one("#hallazgo_md", Markdown).update(
                f"# HALLAZGOS ({self.hallazgo_status_filter})\n\n[INFO] No hay hallazgos en esta categoria."
            )

    def _find_finding_output_dir(self, path: Optional[Path]) -> Optional[Path]:
        if not path:
            return None
        direct = config.OUTPUT_DIR / path.stem
        if direct.exists():
            return direct
        return None

    def _resolve_finding_image(self, out_dir: Optional[Path], mode: str) -> Optional[Path]:
        if not out_dir or not out_dir.exists():
            return None
        if mode == "cutout":
            for nm in ("optical_cutout.png", "tyc1477_cutout.png"):
                if (out_dir / nm).exists():
                    return out_dir / nm
            return None
        if mode == "tess":
            for nm in ("tess_photometric_audit.png", "fig_cd34_111_tess_audit.png", "vsx_fig1_phase_p1.png"):
                if (out_dir / nm).exists():
                    return out_dir / nm
            return None
        if (out_dir / "sim3d_preview.png").exists():
            return out_dir / "sim3d_preview.png"
        return None

    def _render_selected_hallazgo(self) -> None:
        if not self.selected_hallazgo or not self.selected_hallazgo.exists():
            return
        cur_status = db.get_hallazgo_status(self.selected_hallazgo.name, db_path=self.db_path)
        self.query_one("#hallazgo_status_lbl", Label).update(f"ESTADO: [{cur_status}]")
        try:
            content = self.selected_hallazgo.read_text(encoding="utf-8")
        except Exception as exc:
            content = f"[ERROR] No se pudo leer {self.selected_hallazgo.name}: {exc}"
        self.query_one("#hallazgo_md", Markdown).update(content)
        cand = self._find_candidate_for_hallazgo(self.selected_hallazgo)
        out_dir = self._find_finding_output_dir(self.selected_hallazgo)

        # Clasificar perfil fisico adaptativo (5 perfiles nuevos) + animacion ASCII 3D viva + ficha tecnica
        try:
            import json
            from utils.sim3d_renderer import build_finding_technical_summary, classify_system_profile
            from utils.taxonomy import classify_celestial_taxonomy

            audit_data: dict[str, Any] = {}
            if out_dir:
                for af in ("deep_vet_audit.json", "tyc1477_audit.json"):
                    if (out_dir / af).exists():
                        try:
                            audit_data = json.loads((out_dir / af).read_text(encoding="utf-8"))
                            break
                        except Exception:
                            pass
            adaptive_spec = classify_system_profile(
                candidate=cand,
                audit_report=audit_data,
                hallazgo_text=content,
                profile_override=self.sim3d_model_override,
                output_dir=out_dir,
            )
            tax_info = classify_celestial_taxonomy(
                candidate=cand,
                audit_report=audit_data,
                hallazgo_text=content,
                spec_3d=adaptive_spec,
            )
            self.sim3d_adaptive_spec = adaptive_spec
            self._render_3d_ascii_box()
            tech_box = self.query_one("#finding_tech_box", Static)
            tech_box.update(build_finding_technical_summary(adaptive_spec, taxonomy=tax_info))
        except Exception as exc:
            logger.warning("[WARN] Error renderizando Findings 3D/ficha: %s", exc)

    @staticmethod
    def _update_hallazgo_md_status(path: Path, new_status: str) -> None:
        """Sincroniza la etiqueta de estado dentro del archivo Markdown del hallazgo."""
        if not path.exists():
            return
        text = path.read_text(encoding="utf-8")
        badge_line = f"**Estado del hallazgo:** `[{new_status}]`"
        if re.search(r"^\*\*Estado del hallazgo:\*\*.*$", text, flags=re.MULTILINE):
            new_text = re.sub(
                r"^\*\*Estado del hallazgo:\*\*.*$",
                badge_line,
                text,
                count=1,
                flags=re.MULTILINE,
            )
        else:
            lines = text.splitlines()
            insert_idx = 2 if len(lines) >= 2 else len(lines)
            lines.insert(insert_idx, badge_line)
            new_text = "\n".join(lines) + ("\n" if text.endswith("\n") else "")
        path.write_text(new_text, encoding="utf-8")

    def _set_selected_hallazgo_status(self, new_status: str) -> None:
        if not self.selected_hallazgo or not self.selected_hallazgo.exists():
            self._set_status("[WARN] Selecciona primero un hallazgo de la lista.")
            return

        cand = self._find_candidate_for_hallazgo(self.selected_hallazgo)
        tid = cand["target_id"] if cand else None
        applied_cand_status = db.set_hallazgo_status(
            self.selected_hallazgo.name,
            new_status,
            target_id=tid,
            sync_candidate=True,
            db_path=self.db_path,
        )
        try:
            self._update_hallazgo_md_status(self.selected_hallazgo, new_status)
        except Exception as exc:
            logger.warning("[WARN] No se pudo actualizar encabezado MD de %s: %s", self.selected_hallazgo.name, exc)
        try:
            from utils.docx_catalog import update_findings_docx

            update_findings_docx(db_path=self.db_path)
        except Exception as exc:
            logger.warning("[WARN] No se pudo actualizar catalogo DOCX tras cambio de estado: %s", exc)

        retrain_note = ""
        if applied_cand_status and cand and new_status in ("CONFIRMADO", "DESESTIMADO"):
            src = cand["source"]
            if src == "TESS_MULTIVIEW":
                ar = pu_learner.maybe_auto_retrain_pu(db_path=self.db_path)
                if ar and ar.get("trained"):
                    retrain_note = f" | [AUTO-RETRAIN PU AUC={ar['cv_roc_auc']:.3f}]"
            else:
                ar = learner.maybe_auto_retrain(src, db_path=self.db_path)
                if ar and ar.get("trained"):
                    retrain_note = f" | [AUTO-RETRAIN {src} AUC={ar['cv_roc_auc']:.3f}]"

        sync_txt = (
            f" | DB {tid} -> {applied_cand_status}"
            if applied_cand_status
            else " | (sin candidato vinculado en SQLite)"
        )
        self._set_status(f"[OK] Hallazgo {self.selected_hallazgo.name} -> {new_status}{sync_txt}{retrain_note}")
        self.refresh_all()

    @on(Select.Changed, "#sel_hallazgo_status_filter")
    def _on_hallazgo_filter_changed(self, event: Select.Changed) -> None:
        self.hallazgo_status_filter = str(event.value)
        self._refresh_hallazgos_tab()
        self._set_status(f"[OK] Filtro estado: {self.hallazgo_status_filter} ({len(self.hallazgo_files)} findings)")

    @on(Select.Changed, "#sel_hallazgo_category_filter")
    def _on_hallazgo_category_changed(self, event: Select.Changed) -> None:
        self.hallazgo_category_filter = str(event.value)
        self._refresh_hallazgos_tab()
        self._set_status(f"[OK] Filtro categoria: {self.hallazgo_category_filter} ({len(self.hallazgo_files)} findings)")

    @on(Button.Pressed, "#btn_hstat_unv")
    def _btn_hstat_unv(self) -> None:
        self._set_selected_hallazgo_status("SIN_VERIFICAR")

    @on(Button.Pressed, "#btn_hstat_rev")
    def _btn_hstat_rev(self) -> None:
        self._set_selected_hallazgo_status("EN_REVISION")

    @on(Button.Pressed, "#btn_hstat_conf")
    def _btn_hstat_conf(self) -> None:
        self._set_selected_hallazgo_status("CONFIRMADO")

    @on(Button.Pressed, "#btn_hstat_desc")
    def _btn_hstat_desc(self) -> None:
        self._set_selected_hallazgo_status("DESESTIMADO")

    def _render_3d_ascii_box(self) -> None:
        try:
            box = self.query_one("#sim3d_ascii_box", Static)
            pane = self.query_one("#hallazgos_view_pane")
        except Exception:
            return
        if not self.sim3d_enabled or not self.sim3d_adaptive_spec:
            box.display = False
            return
        from utils.sim3d_renderer import render_adaptive_ascii_3d

        box.display = True
        avail_w = pane.content_region.width if pane.content_region.width > 24 else max(48, self.size.width - 50)
        w = max(48, min(86, avail_w))
        h = max(10, min(12, self.size.height // 3))
        box.update(render_adaptive_ascii_3d(self.sim3d_adaptive_spec, self.sim3d_phase, width=w, height=h))

    def _tick_3d_anim(self) -> None:
        if not self.sim3d_enabled or not self.sim3d_adaptive_spec:
            return
        try:
            if self.query_one("#tabs", TabbedContent).active != "tab_findings":
                return
        except Exception:
            return
        self.sim3d_phase = (self.sim3d_phase + 0.16) % (200.0 * 3.14159265)
        self._render_3d_ascii_box()

    @on(Button.Pressed, "#btn_fview_3dwin")
    def _btn_fview_3dwin(self) -> None:
        self.action_popout_3d_sim()

    def _find_candidate_for_hallazgo(self, path: Optional[Path]) -> Optional[dict[str, Any]]:
        """Intenta vincular un archivo de hallazgos/ con su candidato en SQLite para abrir el grafico HD."""
        if not path or not path.exists():
            return None
        haystack = path.name + "\n" + path.read_text(encoding="utf-8", errors="ignore")[:1200]
        m_gaia = re.search(r"GAIA[_\s]+(?:DR[34][_\s]+)?(\d{10,})", haystack, flags=re.IGNORECASE)
        if m_gaia:
            cand = db.get_candidate_by_target_id(f"GAIA {m_gaia.group(1)}", db_path=self.db_path)
            if cand:
                return cand
        m_tic = re.search(r"TIC[_\s]+(\d{5,})", haystack, flags=re.IGNORECASE)
        if m_tic:
            cand = db.get_candidate_by_target_id(f"TIC {m_tic.group(1)}", db_path=self.db_path)
            if cand:
                return cand
        return None

    @on(DataTable.RowHighlighted, "#hallazgos_table")
    def _on_hallazgo_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.row_key is None or event.row_key.value is None:
            return
        try:
            idx = int(event.row_key.value)
        except ValueError:
            return
        if 0 <= idx < len(self.hallazgo_files):
            self.selected_hallazgo = self.hallazgo_files[idx]
            self._render_selected_hallazgo()

    @on(Button.Pressed, "#btn_refresh_hallazgos")
    def _btn_refresh_hallazgos(self) -> None:
        self._refresh_hallazgos_tab()
        self._set_status(f"[OK] Hallazgos actualizados ({len(self.hallazgo_files)} archivos).")

    @on(Button.Pressed, "#btn_hallazgo_hd")
    def _btn_hallazgo_hd(self) -> None:
        cand = self._find_candidate_for_hallazgo(self.selected_hallazgo)
        if not cand:
            self._set_status("[WARN] Este archivo de hallazgos no tiene candidato vinculado en SQLite.")
            return
        subprocess.Popen(
            [sys.executable, "-m", "utils.hd_plot", "--candidate-id", str(cand["id"]), "--db", str(self.db_path)],
            cwd=str(config.BASE_DIR),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        self._set_status(f"[OK] Ventana HD lanzada para {cand['target_id']} desde hallazgos/.")

    @on(Button.Pressed, "#btn_hallazgo_vet")
    def _btn_hallazgo_vet(self) -> None:
        cand = self._find_candidate_for_hallazgo(self.selected_hallazgo)
        if not cand:
            self._set_status("[WARN] Selecciona un hallazgo vinculado a un candidato en SQLite.")
            return
        self._set_status(f"[RUNNING] Vetting estandar completo (Gaia DR4/NSS/SIMBAD/SB9/WDS/VSX/ExoFOP) para {cand['target_id']}...")

        def _worker() -> None:
            try:
                import json
                from utils.deep_vet import run_standard_candidate_vetting

                tic_m = re.search(r"TIC\s*(\d+)", (self.selected_hallazgo.read_text(encoding="utf-8", errors="ignore") if self.selected_hallazgo else ""))
                tic_val = tic_m.group(1) if tic_m else None
                gaia_m = re.search(r"GAIA\s+(\d+)", cand["target_id"])
                gaia_sid = int(gaia_m.group(1)) if gaia_m else None
                res = run_standard_candidate_vetting(
                    target_id=cand["target_id"],
                    source=cand["source"],
                    ra_deg=float(cand["ra"]),
                    dec_deg=float(cand["dec"]),
                    mag=float(cand["mag"]) if cand.get("mag") is not None else None,
                    signal_type=cand["signal_type"],
                    gaia_source_id=gaia_sid,
                    tic_id=tic_val,
                    auto_create_hallazgo=False,
                    db_path=self.db_path,
                )
                out_dir = config.get_object_output_dir(
                    cand["target_id"],
                    stem_override=self.selected_hallazgo.stem if self.selected_hallazgo else None,
                )
                out_json = out_dir / "deep_vet_audit.json"
                out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
                self.call_from_thread(
                    self._set_status,
                    f"[OK] Standard Vet {cand['target_id']}: {res['verdict']} -> output/{out_dir.name}/{out_json.name}",
                )
            except Exception as exc:
                self.call_from_thread(self._set_status, f"[ERROR] Deep Vet fallo: {exc}")

        threading.Thread(target=_worker, daemon=True).start()

    @on(Button.Pressed, "#btn_export_skydex")
    def _btn_export_skydex(self) -> None:
        if not self.selected_hallazgo or not self.selected_hallazgo.exists():
            self._set_status("[WARN] Selecciona un finding en [3] FINDINGS.")
            return
        self._set_status(f"[RUNNING] Generando y validando paquete Skydex para {self.selected_hallazgo.stem}...")

        def _worker() -> None:
            try:
                import json
                from utils.skydex_exporter import export_skydex_package

                out_dir = self._find_finding_output_dir(self.selected_hallazgo) or (config.OUTPUT_DIR / self.selected_hallazgo.stem)
                out_dir.mkdir(parents=True, exist_ok=True)
                audit_data: dict[str, Any] = {}
                for af in ("deep_vet_audit.json", "tyc1477_audit.json"):
                    if (out_dir / af).exists():
                        audit_data = json.loads((out_dir / af).read_text(encoding="utf-8"))
                        break
                cand = self._find_candidate_for_hallazgo(self.selected_hallazgo)
                h_txt = self.selected_hallazgo.read_text(encoding="utf-8", errors="ignore")
                res = export_skydex_package(
                    audit_data,
                    out_dir=out_dir,
                    hallazgo_text=h_txt,
                    candidate=cand,
                    discoverer=getattr(config, "SKYDEX_DISCOVERER", None),
                )
                if not res["validation"]["ok"]:
                    errs = "; ".join(res["validation"]["errors"])[:140]
                    self.call_from_thread(self._set_status, f"[WARN] Skydex pkg con errores: {errs}")
                    return
                self.call_from_thread(
                    self._set_status,
                    f"[OK] Skydex pkg local listo y validado en output/{out_dir.name}/skydex_package/ (sin envio automatico).",
                )
            except Exception as exc:
                self.call_from_thread(self._set_status, f"[ERROR] Skydex export fallo: {exc}")

        threading.Thread(target=_worker, daemon=True).start()

    @on(Button.Pressed, "#btn_export_vsx")
    def _btn_export_vsx(self) -> None:
        cand = self._find_candidate_for_hallazgo(self.selected_hallazgo)
        if not cand:
            self._set_status("[WARN] Selecciona un finding vinculado a un candidato en SQLite.")
            return
        self._set_status(f"[RUNNING] Generando paquete VSX (vsx_submission_ready.md + 3 PNGs) para {cand['target_id']}...")

        def _worker() -> None:
            try:
                from utils.vsx_exporter import export_vsx_package

                out_dir = config.get_object_output_dir(
                    cand["target_id"],
                    stem_override=self.selected_hallazgo.stem if self.selected_hallazgo else None,
                )
                res = export_vsx_package(
                    target_id=cand["target_id"],
                    out_dir=out_dir,
                    db_path=self.db_path,
                )
                self.call_from_thread(
                    self._set_status,
                    f"[OK] VSX listo: Max={res['max_mag']} Min={res['min_mag']} P1={res['period_p1_d']}d Epoch={res['epoch_bjd']} -> output/{out_dir.name}/vsx_submission_ready.md",
                )
            except Exception as exc:
                self.call_from_thread(self._set_status, f"[ERROR] Export VSX fallo: {exc}")

        threading.Thread(target=_worker, daemon=True).start()

    @on(Button.Pressed, "#btn_hallazgo_cutout")
    def _btn_hallazgo_cutout(self) -> None:
        cand = self._find_candidate_for_hallazgo(self.selected_hallazgo)
        if not cand:
            self._set_status("[WARN] Selecciona un hallazgo vinculado a un candidato en SQLite.")
            return
        self._set_status(f"[RUNNING] Descargando recorte optico 2'x2' para {cand['target_id']}...")

        def _worker() -> None:
            try:
                from utils.deep_vet import download_optical_cutout

                out_dir = config.get_object_output_dir(
                    cand["target_id"],
                    stem_override=self.selected_hallazgo.stem if self.selected_hallazgo else None,
                )
                out_png = out_dir / "optical_cutout.png"
                res = download_optical_cutout(
                    ra_deg=float(cand["ra"]),
                    dec_deg=float(cand["dec"]),
                    out_png=out_png,
                    title=f"{cand['target_id']} (2' x 2' Optical Cutout, r = 8\")",
                )
                if res.get("ok"):
                    self.call_from_thread(
                        self._set_status,
                        f"[OK] Cutout ({res['survey']}) guardado en output/{out_dir.name}/{out_png.name}",
                    )
                else:
                    self.call_from_thread(self._set_status, f"[WARN] Cutout fallo: {res.get('errors')}")
            except Exception as exc:
                self.call_from_thread(self._set_status, f"[ERROR] Cutout fallo: {exc}")

        threading.Thread(target=_worker, daemon=True).start()

    @on(DataTable.RowHighlighted, "#cand_table")
    def _on_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.row_key is None or event.row_key.value is None:
            return
        try:
            cid = int(event.row_key.value)
        except ValueError:
            return
        found = next((c for c in self.candidates if c["id"] == cid), None)
        if found:
            self.selected_cand = found
            self._render_selected_candidate()

    def _apply_label(self, status_code: str) -> None:
        if not self.selected_cand:
            self._set_status("[WARN] No candidate selected.")
            return
        cand = self.selected_cand
        db.update_candidate_review(cand["id"], status_code, cand.get("user_notes"), db_path=self.db_path)
        src = cand["source"]
        retrain_note = ""
        if src == "TESS_MULTIVIEW":
            ar = pu_learner.maybe_auto_retrain_pu(db_path=self.db_path)
            if ar and ar.get("trained"):
                retrain_note = f" | [AUTO-RETRAIN PU AUC={ar['cv_roc_auc']:.3f}]"
        else:
            ar = learner.maybe_auto_retrain(src, db_path=self.db_path)
            if ar and ar.get("trained"):
                retrain_note = f" | [AUTO-RETRAIN {src} AUC={ar['cv_roc_auc']:.3f}]"

        self._set_status(f"[OK] {cand['target_id']} -> {status_code}{retrain_note}")
        self.refresh_all()

    @on(Button.Pressed, "#btn_audit_filter")
    def _btn_audit_filter(self) -> None:
        self.action_open_filter()

    @on(Button.Pressed, "#btn_run_audit")
    def _btn_run_audit(self) -> None:
        self.action_run_full_audit()

    @on(Button.Pressed, "#btn_run_audit_all")
    def _btn_run_audit_all(self) -> None:
        self.action_run_audit_all()

    def _set_audit_buttons_state(
        self,
        *,
        running: bool,
        sel_label: str = "Auditar (u)",
        all_label: str = "Auditar Cola Completa (U)",
    ) -> None:
        self._audit_running = running
        for bid, lbl in (("#btn_run_audit", sel_label), ("#btn_run_audit_all", all_label)):
            try:
                b = self.query_one(bid, Button)
                b.disabled = running
                b.label = lbl
            except Exception:
                pass

    def _audit_one_candidate_sync(
        self,
        cand: dict[str, Any],
        *,
        prefix: str = "",
        auto_retrain: bool = True,
    ) -> tuple[str, str]:
        """Ejecuta auditoria de 10 capas sobre un candidato y sincroniza DB/Findings. Retorna (verdict, summary)."""
        gaia_m = re.search(r"GAIA\s+(\d+)", cand["target_id"])
        tic_m = re.search(r"TIC\s+(\d+)", cand["target_id"])
        is_exo_target = (
            cand["source"] == "EXOPLANET"
            or cand.get("signal_type") in ("exoplanet_candidate", "single_transit_candidate")
        )
        cb = lambda msg: self.call_from_thread(self._set_status, f"{prefix}{msg}")
        if is_exo_target:
            from utils.exoplanet_vet import run_exoplanet_deep_vetting

            pd_c = cand.get("plot_data", {}) if isinstance(cand.get("plot_data"), dict) else {}
            sm_c = pd_c.get("star_meta", {}) if isinstance(pd_c.get("star_meta"), dict) else {}
            res = run_exoplanet_deep_vetting(
                target_id=cand["target_id"],
                ra_deg=float(cand["ra"]),
                dec_deg=float(cand["dec"]),
                mag=float(cand["mag"]) if cand.get("mag") is not None else None,
                period_hint=cand.get("period_days"),
                t0_hint_bjd=cand.get("t0_bjd"),
                duration_hint=pd_c.get("duration_days"),
                depth_hint=cand.get("depth_or_amp"),
                r_star_rsun=sm_c.get("r_star_rsun"),
                teff_k=sm_c.get("teff_k"),
                tic_id=tic_m.group(1) if tic_m else sm_c.get("tic_id"),
                gaia_source_id=int(sm_c["gaia_source_id"]) if sm_c.get("gaia_source_id") else None,
                auto_create_hallazgo=True,
                db_path=self.db_path,
                progress_callback=cb,
            )
        else:
            from utils.deep_vet import run_standard_candidate_vetting

            res = run_standard_candidate_vetting(
                target_id=cand["target_id"],
                source=cand["source"],
                ra_deg=float(cand["ra"]),
                dec_deg=float(cand["dec"]),
                mag=float(cand["mag"]) if cand.get("mag") is not None else None,
                signal_type=cand["signal_type"],
                gaia_source_id=int(gaia_m.group(1)) if gaia_m else None,
                tic_id=tic_m.group(1) if tic_m else None,
                auto_create_hallazgo=True,
                run_tess_photometry=True,
                db_path=self.db_path,
                progress_callback=cb,
            )

        verdict = res["verdict"]
        if verdict == "NO_PRIOR_HIT":
            md_file = Path(res["hallazgo_md"]).name if res.get("hallazgo_md") else "findings/"
            conf_code = "CONFIRMED_PLANET" if is_exo_target else "CONFIRMED_ANOMALY"
            db.update_candidate_review(int(cand["id"]), conf_code, cand.get("user_notes"), db_path=self.db_path)
            extra_info = (
                f"Rp={res.get('exoplanet_vet', {}).get('rp_rearth')}Re"
                if is_exo_target
                else f"TESS: {res.get('tess_photometry', {}).get('classification', 'N/A')}"
            )
            summary = f"{prefix}[TRASLADADO A FINDINGS - NO_PRIOR_HIT] {cand['target_id']} -> {md_file} ({extra_info})"
        elif verdict == "AUDIT_INCOMPLETE":
            reason_str = "; ".join(res.get("discard_reasons", []))[:160]
            summary = f"{prefix}[AUDIT INCOMPLETO - NO PROMOVIDO] {cand['target_id']}: {reason_str}"
        else:
            if verdict == "BLENDED_NEIGHBOR":
                fp_code = "FP_CONTAMINATION"
            elif verdict == "FALSE_POSITIVE_BINARY":
                fp_code = "FP_BINARY"
            elif verdict == "FALSE_POSITIVE_SYSTEMATIC":
                fp_code = "FP_NOISE"
            else:
                fp_code = "FP_OTHER"
            reason_str = "; ".join(res.get("discard_reasons", []))[:240]
            db.update_candidate_review(
                int(cand["id"]),
                fp_code,
                f"[AUTO-AUDIT {verdict}] {reason_str}",
                db_path=self.db_path,
            )
            if auto_retrain:
                if cand["source"] == "TESS_MULTIVIEW":
                    pu_learner.maybe_auto_retrain_pu(db_path=self.db_path)
                else:
                    learner.maybe_auto_retrain(cand["source"], db_path=self.db_path)
            summary = f"{prefix}[DESCARTADO -> {fp_code}] {cand['target_id']}: {reason_str[:90]}"
        return verdict, summary

    def action_run_full_audit(self) -> None:
        """Ejecuta el vetting estandar completo sobre el objetivo seleccionado en [2] AUDIT y lo promueve a [3] FINDINGS si es NO_PRIOR_HIT."""
        if self._audit_running:
            self._set_status("[WARN] Ya hay una auditoria en curso. Aguarda unos segundos a que finalice.")
            return
        cand = self.selected_cand
        if not cand and self.candidates:
            try:
                tbl = self.query_one("#cand_table", DataTable)
                row_i = max(0, min(len(self.candidates) - 1, int(tbl.cursor_row or 0)))
                cand = self.candidates[row_i]
                self.selected_cand = cand
            except Exception:
                cand = self.candidates[0]
                self.selected_cand = cand
        if not cand:
            self._set_status("[WARN] No hay objetivos pendientes en [2] AUDIT. Lanza un escaneo en [5] SCAN.")
            return

        self._set_audit_buttons_state(running=True, sel_label="Auditando...", all_label="Auditar Cola Completa (U)")
        self._set_status(
            f"[AUDIT 0/6] Iniciando auditoria de 10 capas para {cand['target_id']}..."
        )

        def _worker() -> None:
            try:
                verdict, summary = self._audit_one_candidate_sync(cand, auto_retrain=True)
                self.call_from_thread(self._set_status, summary)
                if verdict != "AUDIT_INCOMPLETE":
                    self.call_from_thread(self.refresh_all)
            except Exception as exc:
                self.call_from_thread(self._set_status, f"[ERROR] Full Audit fallo: {exc}")
            finally:
                self.call_from_thread(self._set_audit_buttons_state, running=False)

        threading.Thread(target=_worker, daemon=True).start()

    def action_run_audit_all(self) -> None:
        """Audita secuencialmente todos los candidatos PENDING presentes en la cola de [2] AUDIT hasta vaciarla."""
        if self._audit_running:
            self._set_status("[WARN] Ya hay una auditoria en curso. Aguarda a que finalice.")
            return
        queue = [c for c in self.candidates if c.get("user_status") == "PENDING"]
        if not queue:
            all_db = db.get_candidates(
                source=None if self.filter_source == "ALL" else self.filter_source,
                db_path=self.db_path,
            )
            queue = [c for c in all_db if c.get("user_status") == "PENDING"]
        if not queue:
            self._set_status("[INFO] La cola de [2] AUDIT no tiene candidatos PENDING para auditar.")
            return

        total = len(queue)
        self._set_audit_buttons_state(running=True, sel_label="Auditar (u)", all_label=f"Auditando 0/{total}...")
        self._set_status(f"[COLA AUDIT] Iniciando auditoria completa de {total} candidatos en cola...")

        def _worker_all() -> None:
            promoted = 0
            discarded = 0
            incomplete = 0
            errors = 0
            touched_sources: set[str] = set()
            try:
                for idx, cand in enumerate(queue, start=1):
                    prefix = f"[COLA {idx}/{total}] "
                    self.call_from_thread(
                        self._set_audit_buttons_state,
                        running=True,
                        sel_label="Auditar (u)",
                        all_label=f"Auditando {idx}/{total}...",
                    )
                    self.call_from_thread(self._set_status, f"{prefix}Iniciando 10 capas para {cand['target_id']}...")
                    try:
                        verdict, summary = self._audit_one_candidate_sync(
                            cand,
                            prefix=prefix,
                            auto_retrain=False,
                        )
                        if verdict == "NO_PRIOR_HIT":
                            promoted += 1
                            touched_sources.add(cand["source"])
                        elif verdict == "AUDIT_INCOMPLETE":
                            incomplete += 1
                        else:
                            discarded += 1
                            touched_sources.add(cand["source"])
                        self.call_from_thread(self._set_status, summary)
                        self.call_from_thread(self.refresh_all)
                    except Exception as exc:
                        errors += 1
                        self.call_from_thread(
                            self._set_status,
                            f"{prefix}[ERROR] {cand['target_id']}: {exc}",
                        )

                for src in touched_sources:
                    try:
                        if src == "TESS_MULTIVIEW":
                            pu_learner.maybe_auto_retrain_pu(db_path=self.db_path)
                        else:
                            learner.maybe_auto_retrain(src, db_path=self.db_path)
                    except Exception:
                        pass

                self.call_from_thread(self.refresh_all)
                self.call_from_thread(
                    self._set_status,
                    f"[COLA COMPLETADA] {total} auditados | {promoted} -> Findings | {discarded} descartados | {incomplete} incompletos | {errors} errores.",
                )
            finally:
                self.call_from_thread(self._set_audit_buttons_state, running=False)

        threading.Thread(target=_worker_all, daemon=True).start()

    @on(Button.Pressed, "#btn_go_audit")
    def _btn_go_audit(self) -> None:
        self.action_tab_audit()

    @on(Button.Pressed, "#btn_go_findings")
    def _btn_go_findings(self) -> None:
        self.action_tab_findings()

    @on(Button.Pressed, "#btn_go_ml")
    def _btn_go_ml(self) -> None:
        self.action_tab_ml()

    @on(Button.Pressed, "#btn_go_manual")
    def _btn_go_manual(self) -> None:
        self.action_tab_manual()

    @on(Button.Pressed, "#btn_go_export")
    def _btn_go_export(self) -> None:
        self.action_tab_export()

    @on(Button.Pressed, "#btn_go_releases")
    def _btn_go_releases(self) -> None:
        self.action_tab_releases()

    @on(Button.Pressed, "#btn_refresh_releases")
    def _btn_refresh_releases(self) -> None:
        self._refresh_releases_tab()
        self._set_status("[OK] RELEASES.md actualizado.")

    def _switch_tab(self, tab_id: str) -> None:
        self.set_focus(None)
        tabs = self.query_one("#tabs", TabbedContent)
        tabs.active = tab_id

    # --- Actions ---
    def action_tab_home(self) -> None:
        self._refresh_home_tab()
        self._switch_tab("tab_home")

    def action_tab_audit(self) -> None:
        self._switch_tab("tab_audit")

    def action_tab_findings(self) -> None:
        self._refresh_hallazgos_tab()
        self._switch_tab("tab_findings")

    def action_tab_ml(self) -> None:
        self._switch_tab("tab_ml")

    def action_tab_manual(self) -> None:
        self._switch_tab("tab_manual")

    def action_tab_export(self) -> None:
        self._switch_tab("tab_export")

    def action_tab_releases(self) -> None:
        self._refresh_releases_tab()
        self._switch_tab("tab_releases")

    def action_label_planet(self) -> None:
        self._apply_label("CONFIRMED_PLANET")

    def action_label_variable(self) -> None:
        self._apply_label("CONFIRMED_VARIABLE")

    def action_label_anomaly(self) -> None:
        self._apply_label("CONFIRMED_ANOMALY")

    def action_label_fp_noise(self) -> None:
        self._apply_label("FP_NOISE")

    def action_label_fp_binary(self) -> None:
        self._apply_label("FP_BINARY")

    def action_label_fp_contam(self) -> None:
        self._apply_label("FP_CONTAMINATION")

    def action_label_fp_other(self) -> None:
        self._apply_label("FP_OTHER")

    def action_toggle_ascii_3d(self) -> None:
        self.sim3d_enabled = not self.sim3d_enabled
        self._render_3d_ascii_box()
        self._set_status(f"[OK] Animacion ASCII 3D: {'ON' if self.sim3d_enabled else 'OFF'}")

    def action_popout_3d_sim(self) -> None:
        active_tab = self.query_one("#tabs", TabbedContent).active
        target_cand = (
            self._find_candidate_for_hallazgo(self.selected_hallazgo)
            if active_tab == "tab_findings"
            else self.selected_cand
        )
        cmd = [sys.executable, "-m", "utils.sim3d_renderer", "--db", str(self.db_path)]
        if target_cand is not None:
            cmd.extend(["--candidate-id", str(target_cand["id"])])
        if active_tab == "tab_findings" and self.selected_hallazgo is not None:
            cmd.extend(["--hallazgo", str(self.selected_hallazgo)])
        if self.sim3d_model_override:
            cmd.extend(["--profile", self.sim3d_model_override])
        subprocess.Popen(
            cmd,
            cwd=str(config.BASE_DIR),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        label = target_cand["target_id"] if target_cand else (self.selected_hallazgo.stem if self.selected_hallazgo else "selected finding")
        self._set_status(f"[OK] Simulador 3D HTML5 interactivo + Imagen Real abierto para {label}.")

    def action_popout_hd_graph(self) -> None:
        active_tab = self.query_one("#tabs", TabbedContent).active
        target_cand = (
            self._find_candidate_for_hallazgo(self.selected_hallazgo)
            if active_tab == "tab_findings"
            else self.selected_cand
        )
        if not target_cand:
            self._set_status("[WARN] No candidate selected for HD graph.")
            return
        cid = target_cand["id"]
        subprocess.Popen(
            [sys.executable, "-m", "utils.hd_plot", "--candidate-id", str(cid), "--db", str(self.db_path)],
            cwd=str(config.BASE_DIR),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        self._set_status(f"[OK] Launched HD Matplotlib window for {target_cand['target_id']} (non-blocking).")

    def action_edit_notes(self) -> None:
        if not self.selected_cand:
            return
        cand = self.selected_cand

        def _on_notes(new_notes: Optional[str]) -> None:
            if new_notes is None:
                return
            db.update_candidate_review(cand["id"], cand["user_status"], new_notes or None, db_path=self.db_path)
            self._set_status(f"[OK] Notes updated for {cand['target_id']}.")
            self.refresh_all()

        self.push_screen(NotesModal(cand["target_id"], cand.get("user_notes") or ""), _on_notes)

    def action_open_filter(self) -> None:
        def _on_filter(cfg: Optional[dict[str, str]]) -> None:
            if not cfg:
                return
            self.filter_source = cfg["source"]
            self.filter_status = cfg["status"]
            self.order_by = cfg["order_by"]
            self._set_status(
                f"[OK] Filters applied: source={self.filter_source}, status={self.filter_status}, sort={self.order_by}"
            )
            self.refresh_all()

        self.push_screen(FilterModal(self.filter_source, self.filter_status, self.order_by), _on_filter)

    def action_retrain_ml(self) -> None:
        r_e = learner.train_model("EXOPLANET", db_path=self.db_path)
        r_t = learner.train_model("TESS", db_path=self.db_path)
        r_g = learner.train_model("GAIA", db_path=self.db_path)
        r_p = pu_learner.train_pu_model(db_path=self.db_path)
        parts = []
        for name, res in (("EXO", r_e), ("TESS", r_t), ("GAIA", r_g), ("PU", r_p)):
            if res.get("trained"):
                parts.append(f"{name}:OK(AUC={res['cv_roc_auc']:.3f})")
            else:
                parts.append(f"{name}:{res.get('reason', 'SKIP')}")
        self._set_status("[RETRAIN] " + " | ".join(parts))
        self.refresh_all()

    def action_export_reports(self) -> None:
        n, csv_p, md_p = export_confirmed_reports(db_path=self.db_path)
        msg = f"[OK] Exported {n} confirmed targets -> {csv_p.name} & {md_p.name}"
        self.query_one("#export_status_box", Static).update(msg)
        self._set_status(msg)

    @on(Button.Pressed, "#btn_export")
    def _btn_export_pressed(self) -> None:
        self.action_export_reports()

    def _open_link(self, key: str) -> None:
        if not self.selected_cand:
            return
        c = self.selected_cand
        links = build_external_links(c["target_id"], float(c["ra"]), float(c["dec"]), c["source"])
        url = links[key]
        try:
            webbrowser.open(url)
        except Exception:
            pass
        self._set_status(f"[LINK] {key}: {url}")

    def action_open_aladin(self) -> None:
        self._open_link("Aladin Lite")

    def action_open_exofop(self) -> None:
        self._open_link("ExoFOP-TESS")

    def action_open_vsx(self) -> None:
        self._open_link("VSX (AAVSO)")

    def action_open_simbad(self) -> None:
        self._open_link("SIMBAD")

    # --- Tab 5: Quick Preset & Custom Scan background worker ---
    def _current_preset_region(self) -> dict[str, Any]:
        return config.SKY_PRESET_REGIONS[self._region_idx % len(config.SKY_PRESET_REGIONS)]

    def _update_scan_region_label(self) -> None:
        reg = self._current_preset_region()
        try:
            self.query_one("#scan_region_lbl", Label).update(
                f"PROXIMA REGION AUTO: {reg['name']}  [RA={reg['ra']:.1f} deg, Dec={reg['dec']:+.1f} deg]"
            )
        except Exception:
            pass

    def _scan_log(self, msg: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        try:
            self.query_one("#scan_console_log", RichLog).write(f"[{ts}] {msg}")
        except Exception:
            pass

    @on(Button.Pressed, "#btn_rotate_region")
    def _btn_rotate_region(self) -> None:
        self._region_idx = (self._region_idx + 1) % len(config.SKY_PRESET_REGIONS)
        reg = self._current_preset_region()
        self._update_scan_region_label()
        self._scan_log(f"[REGION] Cambiada a: {reg['name']} (RA={reg['ra']:.1f}, Dec={reg['dec']:+.1f})")
        self._set_status(f"[OK] Siguiente region de escaneo: {reg['name']}")

    @on(Button.Pressed, "#btn_scan_go_audit")
    def _btn_scan_go_audit(self) -> None:
        self.action_tab_audit()

    @on(Button.Pressed, "#btn_scan_clear_log")
    def _btn_scan_clear_log(self) -> None:
        self.query_one("#scan_console_log", RichLog).clear()
        self._scan_log("[INFO] Consola limpiada.")

    @on(Button.Pressed, "#btn_preset_deep_gaia")
    def _btn_preset_deep_gaia(self) -> None:
        reg = self._current_preset_region()
        self._region_idx = (self._region_idx + 1) % len(config.SKY_PRESET_REGIONS)
        self._update_scan_region_label()
        self._start_scan_worker(
            mode="deep-gaia",
            region_name=reg["name"],
            ra_val=reg["ra"],
            dec_or_ramax=reg["dec"],
            radius_val=12.0,
            limit_val=2500,
            mag_min=9.0,
            mag_max=13.5,
            p1=2.0,
            p2=15.0,
            cats=None,
        )

    @on(Button.Pressed, "#btn_preset_exoplanet")
    def _btn_preset_exoplanet(self) -> None:
        reg = self._current_preset_region()
        self._region_idx = (self._region_idx + 1) % len(config.SKY_PRESET_REGIONS)
        self._update_scan_region_label()
        self._start_scan_worker(
            mode="exoplanet-deep",
            region_name=reg["name"],
            ra_val=reg["ra"],
            dec_or_ramax=reg["dec"],
            radius_val=config.EXO_DEFAULT_RADIUS_DEG,
            limit_val=config.EXO_MAX_TARGETS_PER_SCAN,
            mag_min=config.EXO_TMAG_MIN,
            mag_max=config.EXO_TMAG_MAX,
            p1=config.EXO_MAX_CONTRATIO,
            p2=config.EXO_MAX_GAIA_RUWE,
            cats=None,
        )

    @on(Button.Pressed, "#btn_preset_multiview")
    def _btn_preset_multiview(self) -> None:
        reg = self._current_preset_region()
        self._region_idx = (self._region_idx + 1) % len(config.SKY_PRESET_REGIONS)
        self._update_scan_region_label()
        self._start_scan_worker(
            mode="multiview",
            region_name=reg["name"],
            ra_val=reg["ra"],
            dec_or_ramax=reg["dec"],
            radius_val=2.0,
            limit_val=25,
            mag_min=10.5,
            mag_max=13.5,
            p1=0.5,
            p2=10.0,
            cats=None,
        )

    @on(Button.Pressed, "#btn_preset_tess")
    def _btn_preset_tess(self) -> None:
        reg = self._current_preset_region()
        self._region_idx = (self._region_idx + 1) % len(config.SKY_PRESET_REGIONS)
        self._update_scan_region_label()
        self._start_scan_worker(
            mode="tess",
            region_name=reg["name"],
            ra_val=reg["ra"],
            dec_or_ramax=reg["dec"],
            radius_val=2.0,
            limit_val=25,
            mag_min=10.5,
            mag_max=13.5,
            p1=0.5,
            p2=10.0,
            cats=None,
        )

    @on(Button.Pressed, "#btn_preset_gaia")
    def _btn_preset_gaia(self) -> None:
        reg = self._current_preset_region()
        self._region_idx = (self._region_idx + 1) % len(config.SKY_PRESET_REGIONS)
        self._update_scan_region_label()
        self._start_scan_worker(
            mode="gaia",
            region_name=reg["name"],
            ra_val=reg["ra_min"],
            dec_or_ramax=reg["ra_max"],
            radius_val=3.0,
            limit_val=1000,
            mag_min=9.5,
            mag_max=14.0,
            p1=1.8,
            p2=15.0,
            cats=None,
        )

    @on(Button.Pressed, "#btn_launch_scan")
    def _launch_manual_scan(self) -> None:
        mode = str(self.query_one("#m_mode", Select).value)
        try:
            ra_val = float(self.query_one("#m_ra", Input).value.strip())
            dec_or_ramax = float(self.query_one("#m_dec_or_ramax", Input).value.strip())
            radius_val = float(self.query_one("#m_radius", Input).value.strip())
            limit_val = int(self.query_one("#m_limit", Input).value.strip())
            mag_min = float(self.query_one("#m_mag_min", Input).value.strip())
            mag_max = float(self.query_one("#m_mag_max", Input).value.strip())
            p1 = float(self.query_one("#m_p1", Input).value.strip())
            p2 = float(self.query_one("#m_p2", Input).value.strip())
            cats_raw = self.query_one("#m_cats", Input).value.strip()
        except ValueError as exc:
            self.query_one("#manual_log_box", Static).update(f"[ERROR] Parametro numerico invalido: {exc}")
            self._scan_log(f"[ERROR] Parametro numerico invalido: {exc}")
            return

        cats = None if (not cats_raw or cats_raw.upper() == "ALL") else {s.strip() for s in cats_raw.split(",") if s.strip()}
        self._start_scan_worker(
            mode=mode,
            region_name=f"Custom ({ra_val:.1f}, {dec_or_ramax:+.1f})",
            ra_val=ra_val,
            dec_or_ramax=dec_or_ramax,
            radius_val=radius_val,
            limit_val=limit_val,
            mag_min=mag_min,
            mag_max=mag_max,
            p1=p1,
            p2=p2,
            cats=cats,
        )

    def _start_scan_worker(
        self,
        mode: str,
        region_name: str,
        ra_val: float,
        dec_or_ramax: float,
        radius_val: float,
        limit_val: int,
        mag_min: float,
        mag_max: float,
        p1: float,
        p2: float,
        cats: Optional[set[str]],
    ) -> None:
        if self._scan_running:
            self._set_status("[WARN] Ya hay un escaneo corriendo en segundo plano.")
            self._scan_log("[WARN] Espera a que termine el escaneo activo antes de lanzar otro.")
            return

        self._scan_running = True
        self.query_one("#manual_log_box", Static).update(f"[RUNNING] Iniciando {mode.upper()} en {region_name}...")
        self._scan_log("=" * 64)
        self._scan_log(f"[START] Modo={mode.upper()} | Region={region_name} | Limit={limit_val}")
        self._scan_log("[INFO] Los candidatos encontrados se guardaran en [2] AUDIT para que los audites con [u].")

        def _worker() -> None:
            last_msg = [""]

            def _cb(frac: float, msg: str) -> None:
                self.call_from_thread(
                    self.query_one("#manual_log_box", Static).update,
                    f"{_ascii_bar(frac)}  {msg}",
                )
                if msg != last_msg[0]:
                    last_msg[0] = msg
                    self.call_from_thread(self._scan_log, msg)

            try:
                if mode == "tess":
                    from pipelines.tess_scanner import scan_tess_region

                    res = scan_tess_region(
                        ra=ra_val,
                        dec=dec_or_ramax,
                        radius_deg=radius_val,
                        limit=limit_val,
                        db_path=self.db_path,
                        tmag_min=mag_min,
                        tmag_max=mag_max,
                        max_contratio=p1,
                        bls_min_sde=p2,
                        target_categories=cats,
                        run_standard_vet=False,
                        progress_callback=_cb,
                    )
                elif mode == "gaia":
                    from pipelines.gaia_scanner import scan_gaia_strip

                    res = scan_gaia_strip(
                        ra_min=ra_val,
                        ra_max=dec_or_ramax,
                        limit=limit_val,
                        db_path=self.db_path,
                        gmag_min=mag_min,
                        gmag_max=mag_max,
                        ruwe_min=p1,
                        ruwe_max=p2,
                        run_standard_vet=False,
                        progress_callback=_cb,
                    )
                elif mode == "exoplanet-deep":
                    from pipelines.exoplanet_scanner import run_exoplanet_deep_scan

                    res = run_exoplanet_deep_scan(
                        ra=ra_val,
                        dec=dec_or_ramax,
                        radius_deg=max(0.5, radius_val),
                        limit=max(1, limit_val),
                        tmag_min=mag_min,
                        tmag_max=mag_max,
                        max_contratio=min(0.5, max(0.01, p1)) if p1 <= 1.0 else config.EXO_MAX_CONTRATIO,
                        max_ruwe=p2 if 1.05 <= p2 <= 3.0 else config.EXO_MAX_GAIA_RUWE,
                        db_path=self.db_path,
                        progress_callback=lambda msg: _cb(0.5, msg),
                    )
                elif mode == "deep-gaia":
                    from pipelines.gaia_scanner import scan_gaia_deep_cone

                    res = scan_gaia_deep_cone(
                        ra=ra_val,
                        dec=dec_or_ramax,
                        radius_deg=max(1.0, radius_val),
                        limit=limit_val,
                        db_path=self.db_path,
                        gmag_min=mag_min,
                        gmag_max=mag_max,
                        ruwe_min=p1,
                        ruwe_max=p2,
                        run_standard_vet=False,
                        progress_callback=_cb,
                    )
                else:
                    from pipelines.multiview_scanner import scan_multiview_region

                    res = scan_multiview_region(
                        ra=ra_val,
                        dec=dec_or_ramax,
                        radius_deg=radius_val,
                        limit=limit_val,
                        db_path=self.db_path,
                        tmag_min=mag_min,
                        tmag_max=mag_max,
                        max_contratio=p1,
                        target_categories=cats,
                        run_standard_vet=False,
                        progress_callback=_cb,
                    )

                n_scanned = res.get("fetched", res.get("processed", 0))
                n_cands = res.get("candidates", 0)
                n_known = res.get("known_objects", 0)
                n_nosig = res.get("no_signal", 0)
                n_err = res.get("errors", 0)

                summary_line = (
                    f"[RESUMEN {mode.upper()}] Region: {region_name} | Analizadas: {n_scanned} | "
                    f"Nuevos en [2] AUDIT: {n_cands} | Conocidos: {n_known} | Sin senal: {n_nosig} | Errores: {n_err}"
                )
                self.call_from_thread(self.query_one("#manual_log_box", Static).update, summary_line)
                self.call_from_thread(self._scan_log, summary_line)
                if n_cands > 0:
                    self.call_from_thread(
                        self._scan_log,
                        f"[SIGUIENTE PASO] Hay {n_cands} candidato(s) nuevo(s) en [2] AUDIT. Entra con tecla [2] o boton 'Ir a [2] AUDIT', elegi uno y presiona [u] para auditar con las 10 capas!",
                    )
                else:
                    self.call_from_thread(
                        self._scan_log,
                        "[INFO] No hubo candidatos nuevos en esta region. Podes volver a apretar el boton para escanear la siguiente region automaticamente.",
                    )
                self.call_from_thread(self._set_status, f"[OK] {mode.upper()} finalizado: {n_cands} candidatos en [2] AUDIT.")
                self.call_from_thread(self.refresh_all)
            except Exception as exc:
                self.call_from_thread(self.query_one("#manual_log_box", Static).update, f"[ERROR] {exc}")
                self.call_from_thread(self._scan_log, f"[ERROR] Fallo el escaneo: {exc}")
            finally:
                self._scan_running = False

        threading.Thread(target=_worker, daemon=True).start()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pocho Terminal UI (Textual + plotext)")
    parser.add_argument("--db", type=Path, default=config.DB_PATH)
    args = parser.parse_args(argv)
    app = PochoTUI(db_path=args.db)
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
