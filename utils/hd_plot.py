"""Ventana grafica Matplotlib de alta resolucion bajo demanda (tecla 'g' en tui.py)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
import db


def _configure_dark_style(plt: Any) -> None:
    plt.style.use("dark_background")
    plt.rcParams.update(
        {
            "figure.facecolor": "#0d1117",
            "axes.facecolor": "#161b22",
            "axes.edgecolor": "#30363d",
            "axes.labelcolor": "#c9d1d9",
            "xtick.color": "#8b949e",
            "ytick.color": "#8b949e",
            "grid.color": "#21262d",
            "text.color": "#c9d1d9",
            "font.family": "monospace",
        }
    )


def render_candidate_hd(
    candidate: dict[str, Any],
    save_png: Optional[Path] = None,
) -> None:
    """Renderiza los paneles HD de un candidato (TESS/Plan C o GAIA) con estilo oscuro minimalista."""
    import matplotlib

    if save_png is not None:
        matplotlib.use("Agg")
    else:
        for _bk in ("QtAgg", "TkAgg", "GTK3Agg"):
            try:
                matplotlib.use(_bk, force=True)
                break
            except Exception:
                continue
    import matplotlib.pyplot as plt

    _configure_dark_style(plt)

    src = candidate["source"]
    target_id = candidate["target_id"]
    pd_data = candidate.get("plot_data", {})

    if src == "GAIA":
        fig, (ax_hr, ax_tbl) = plt.subplots(1, 2, figsize=(13, 6), gridspec_kw={"width_ratios": [1.5, 1.0]})
        fig.suptitle(
            f"POCHO HD INSPECTOR | {target_id} | {candidate['signal_type']} | SCORE: {candidate['final_score']:.3f}",
            fontsize=11,
            fontweight="bold",
        )

        bg_x = pd_data.get("bg_bp_rp", [])
        bg_y = pd_data.get("bg_abs_mag_g", [])
        if bg_x and bg_y:
            ax_hr.scatter(bg_x, bg_y, s=14, color="#6e7681", alpha=0.5, label="Batch background (400)")

        cx = pd_data.get("cand_bp_rp")
        cy = pd_data.get("cand_abs_mag_g")
        if cx is not None and cy is not None:
            ax_hr.scatter([cx], [cy], s=180, color="#f85149", marker="*", zorder=5, label=target_id)

        ax_hr.invert_yaxis()
        ax_hr.set_title(f"Hertzsprung-Russell Diagram ({pd_data.get('gaia_table', 'Gaia')})")
        ax_hr.set_xlabel("Color BP - RP [mag]")
        ax_hr.set_ylabel("Absolute Magnitude M_G [mag]")
        ax_hr.grid(True, linestyle="--", alpha=0.4)
        ax_hr.legend(loc="best", frameon=True)

        ax_tbl.axis("off")
        metrics = pd_data.get("astrometric_metrics") or candidate.get("features", {})
        lines = [
            f"TARGET:   {target_id}",
            f"RA / DEC: {candidate['ra']:.6f}, {candidate['dec']:+.6f}",
            f"G MAG:    {candidate.get('mag', 0.0):.4f}",
            f"STATUS:   [{candidate.get('user_status', 'PENDING')}]",
            f"SCORES:   H={candidate['heuristic_score']:.3f} | ML={candidate.get('ml_score')} | F={candidate['final_score']:.3f}",
            "-" * 42,
            "ASTROMETRIC METRICS:",
        ]
        for k, v in metrics.items():
            lines.append(f"  {k:<30s}: {v}")
        ax_tbl.text(
            0.02,
            0.96,
            "\n".join(lines),
            va="top",
            ha="left",
            fontsize=9,
            family="monospace",
        )
    else:
        fig, axes = plt.subplots(3, 1, figsize=(12, 9), constrained_layout=True)
        ranks = pd_data.get("ranks")
        rank_str = ""
        if ranks:
            rank_str = f" | RANKS P#{ranks['physical']} M#{ranks['morph']} S#{ranks['struct']}"
        fig.suptitle(
            f"POCHO HD INSPECTOR | {target_id} [{src}] | {candidate['signal_type']} | SCORE: {candidate['final_score']:.3f}{rank_str}",
            fontsize=11,
            fontweight="bold",
        )

        # Panel 1: Curva completa con sombreado rojo en discord y azul en motif
        ax1 = axes[0]
        raw_t = pd_data.get("raw_time", [])
        raw_f = pd_data.get("raw_flux", [])
        ax1.scatter(raw_t, raw_f, s=5, color="#58a6ff", alpha=0.75, label="Normalized flux")

        dw = pd_data.get("discord_window") or {}
        if dw.get("t_start") is not None and dw.get("t_end") is not None:
            ax1.axvspan(dw["t_start"], dw["t_end"], color="#f85149", alpha=0.30, label="Matrix Profile DISCORD")

        mws = pd_data.get("motif_windows") or []
        for idx, mw in enumerate(mws):
            if mw.get("t_start") is not None and mw.get("t_end") is not None:
                lbl = "Matrix Profile MOTIF" if idx == 0 else None
                ax1.axvspan(mw["t_start"], mw["t_end"], color="#388bfd", alpha=0.22, label=lbl)

        ax1.set_title("Full Light Curve")
        ax1.set_xlabel("Time [BTJD / days]")
        ax1.set_ylabel("Normalized Flux")
        ax1.grid(True, linestyle="--", alpha=0.35)
        ax1.legend(loc="upper right", fontsize=8)

        # Panel 2: Curva plegada en fase + mediana binneada en rojo
        ax2 = axes[1]
        fp = pd_data.get("folded_phase", [])
        ff = pd_data.get("folded_flux", [])
        bp = pd_data.get("binned_phase", [])
        bf = pd_data.get("binned_flux", [])
        ax2.scatter(fp, ff, s=6, color="#8b949e", alpha=0.45, label="Folded points")
        if bp and bf:
            ax2.plot(bp, bf, color="#f85149", linewidth=2.0, label="Binned median (50)")
        p_txt = f"{candidate['period_days']:.5f} d" if candidate.get("period_days") else "N/A (Single / Aperiodic)"
        ax2.set_title(f"Phase-Folded Light Curve (Period: {p_txt})")
        ax2.set_xlabel("Phase [-0.5, 0.5]")
        ax2.set_ylabel("Normalized Flux")
        ax2.grid(True, linestyle="--", alpha=0.35)
        ax2.legend(loc="upper right", fontsize=8)

        # Panel 3: Periodograma o desglose de rangos RRF
        ax3 = axes[2]
        if ranks and src == "TESS_MULTIVIEW":
            feats = candidate.get("features", {})
            labels = ["Physical", "Morph (MP)", "Structural (AE+IF)", "RRF Norm"]
            vals = [
                float(feats.get("score_physical", 0.0)),
                min(1.0, max(0.0, (float(feats.get("score_morph", 0.0)) + 2.0) / 5.0)),
                float(feats.get("score_struct", 0.0)),
                float(pd_data.get("rrf_norm", candidate["heuristic_score"])),
            ]
            colors = ["#58a6ff", "#f85149", "#d29922", "#3fb950"]
            bars = ax3.barh(labels, vals, color=colors)
            ax3.set_xlim(0, 1.15)
            ax3.set_title(
                f"Multi-View RRF Breakdown (Ranks -> PHYS: #{ranks['physical']} | MORPH: #{ranks['morph']} | STRUCT: #{ranks['struct']})"
            )
            ax3.set_xlabel("Normalized View Score")
            ax3.grid(True, axis="x", linestyle="--", alpha=0.35)
            for bar, v in zip(bars, vals):
                ax3.text(v + 0.02, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center", fontsize=8)
        else:
            pg_p = pd_data.get("periodogram_period", [])
            pg_pw = pd_data.get("periodogram_power", [])
            ax3.plot(pg_p, pg_pw, color="#3fb950", linewidth=1.2)
            if candidate.get("period_days"):
                ax3.axvline(
                    float(candidate["period_days"]),
                    color="#f85149",
                    linestyle="--",
                    linewidth=1.4,
                    label=f"Best P = {candidate['period_days']:.4f} d",
                )
                ax3.legend(loc="upper right", fontsize=8)
            ax3.set_title(f"Periodogram ({pd_data.get('detector', 'TESS')})")
            ax3.set_xlabel("Period [days]")
            ax3.set_ylabel("Power")
            ax3.grid(True, linestyle="--", alpha=0.35)

    if save_png is not None:
        save_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(save_png), dpi=130)
        plt.close(fig)
    else:
        def _on_key(event: Any) -> None:
            if (event.key or "").lower() in ("escape", "q"):
                plt.close(fig)
        fig.canvas.mpl_connect("key_press_event", _on_key)
        plt.show()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pocho HD Matplotlib Plotter")
    parser.add_argument("--candidate-id", type=int, required=True)
    parser.add_argument("--db", type=Path, default=config.DB_PATH)
    parser.add_argument("--save-png", type=Path, default=None)
    args = parser.parse_args(argv)

    cand = db.get_candidate_by_id(args.candidate_id, db_path=args.db)
    if cand is None:
        print(f"[ERROR] Candidate id={args.candidate_id} not found.", file=sys.stderr)
        return 1

    render_candidate_hd(cand, save_png=args.save_png)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
