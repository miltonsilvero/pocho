"""Visor nativo de imagenes PNG en consola mediante Pillow + half-blocks Unicode (24-bit TrueColor RGB)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from PIL import Image
from rich.style import Style
from rich.text import Text

HALF_UPPER = "\u2580"  # '▀' (top pixel = fg, bottom pixel = bg -> aspecto 2:1 en terminal)


def render_image_halfblock(
    image_path: Path | str,
    max_width: int = 80,
    max_height: int = 18,
    title: Optional[str] = None,
) -> Text:
    """
    Convierte una imagen PNG/JPG en Rich Text usando half-blocks Unicode ('▀')
    con color TrueColor RGB de 24 bits y correccion de aspecto 2:1 sin desbordes.
    """
    p = Path(image_path)
    out = Text(no_wrap=True)
    if not p.exists():
        out.append(f"[INFO] Imagen no disponible: {p.name}", style="dim yellow")
        return out

    w_cols = max(24, int(max_width))
    h_rows = max(6, int(max_height))
    # Cada fila de terminal representa 2 pixeles verticales
    avail_px_w = w_cols
    avail_px_h = max(8, (h_rows - (1 if title else 0)) * 2)

    try:
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            iw, ih = rgb.size
            if iw <= 0 or ih <= 0:
                out.append(f"[WARN] Imagen vacia: {p.name}", style="yellow")
                return out

            scale = min(avail_px_w / float(iw), avail_px_h / float(ih))
            new_w = max(8, int(round(iw * scale)))
            new_h = max(4, int(round(ih * scale)))
            if new_h % 2 == 1:
                new_h = max(2, new_h - 1)

            resized = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)
            pixels = resized.load()
    except Exception as exc:
        out.append(f"[ERROR] No se pudo renderizar {p.name}: {exc}", style="red")
        return out

    if title:
        hdr = f" {title} ({p.name}) "[:w_cols].ljust(w_cols, "-")
        out.append(hdr + "\n", style="bold cyan")

    # Centrar horizontalmente si sobra espacio
    pad_l = max(0, (w_cols - new_w) // 2)
    pad_str = " " * pad_l

    for y in range(0, new_h, 2):
        if pad_l > 0:
            out.append(pad_str)
        # Agrupar runs contiguos de igual (fg, bg) para acelerar el renderizado en Textual
        y_bot = min(y + 1, new_h - 1)
        run_chars: list[str] = []
        cur_pair: Optional[tuple[tuple[int, int, int], tuple[int, int, int]]] = None
        for x in range(new_w):
            top = pixels[x, y]
            bot = pixels[x, y_bot]
            pair = (top, bot)
            if pair == cur_pair:
                run_chars.append(HALF_UPPER)
            else:
                if run_chars and cur_pair is not None:
                    tr, tg, tb = cur_pair[0]
                    br, bg, bb = cur_pair[1]
                    out.append(
                        "".join(run_chars),
                        style=Style(color=f"rgb({tr},{tg},{tb})", bgcolor=f"rgb({br},{bg},{bb})"),
                    )
                cur_pair = pair
                run_chars = [HALF_UPPER]
        if run_chars and cur_pair is not None:
            tr, tg, tb = cur_pair[0]
            br, bg, bb = cur_pair[1]
            out.append(
                "".join(run_chars),
                style=Style(color=f"rgb({tr},{tg},{tb})", bgcolor=f"rgb({br},{bg},{bb})"),
            )
        if y + 2 < new_h:
            out.append("\n")

    return out
