"""Widget portátil em ipywidgets para rotulação manual em Jupyter local ou VM."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from cufs_cnn.data import VALID_IMAGE_EXTENSIONS


def launch_labeler(
    photos_dir: Path,
    labels_path: Path,
    target_size: tuple[int, int] = (250, 200),
) -> Any:
    """Exibe interface interativa em Jupyter para rotular imagens (0=Masculino, 1=Feminino)."""
    try:
        from IPython.display import display
        from ipywidgets import Button, HBox, Output, VBox
    except ImportError as exc:
        raise RuntimeError(
            "ipywidgets e IPython são necessários para rotulação interativa. "
            "Instale com `pip install -e \".[notebook]\"`."
        ) from exc

    photos_root = Path(photos_dir)
    csv_path = Path(labels_path)
    if not photos_root.is_dir():
        raise FileNotFoundError(f"Diretório de imagens não encontrado: {photos_root}")

    file_list = sorted(
        p.name
        for p in photos_root.iterdir()
        if p.is_file() and p.suffix.lower() in VALID_IMAGE_EXTENSIONS
    )

    if csv_path.exists():
        existing = pd.read_csv(csv_path)
        label_map: dict[str, int] = dict(
            zip(existing["filename"].astype(str), existing["label"].astype(int), strict=False)
        )
    else:
        label_map = {}

    pending = [fname for fname in file_list if fname not in label_map]
    state = {"index": 0}

    output = Output()
    male_btn = Button(description="Masculino (0)", button_style="info")
    female_btn = Button(description="Feminino (1)", button_style="warning")
    skip_btn = Button(description="Pular")
    save_btn = Button(description="Salvar Progresso", button_style="success")

    def _render_current() -> None:
        with output:
            output.clear_output(wait=True)
            idx = state["index"]
            if idx >= len(pending):
                print(
                    f"Rotulação concluída! {len(label_map)}/{len(file_list)} imagens rotuladas."
                )
                return
            filename = pending[idx]
            img_path = photos_root / filename
            height, width = target_size
            with Image.open(img_path) as img:
                resized = img.convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
                fig, ax = plt.subplots(figsize=(4, 5))
                ax.imshow(resized)
                ax.axis("off")
                ax.set_title(f"[{idx + 1}/{len(pending)}] {filename}")
                plt.show()
                plt.close(fig)

    def _assign(label: int) -> None:
        idx = state["index"]
        if idx < len(pending):
            label_map[pending[idx]] = label
            state["index"] += 1
        _render_current()

    def _skip(_: Any) -> None:
        state["index"] += 1
        _render_current()

    def _save(_: Any) -> None:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(
            [{"filename": k, "label": v} for k, v in label_map.items()],
            columns=["filename", "label"],
        )
        df.to_csv(csv_path, index=False)
        with output:
            print(f"Progresso salvo em {csv_path} ({len(df)} rótulos).")

    male_btn.on_click(lambda _: _assign(0))
    female_btn.on_click(lambda _: _assign(1))
    skip_btn.on_click(_skip)
    save_btn.on_click(_save)

    ui = VBox([output, HBox([male_btn, female_btn, skip_btn, save_btn])])
    display(ui)
    _render_current()
    return ui
