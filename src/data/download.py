"""
Descarga/actualiza los datasets base desde martj42/international_results.
Esta fuente se actualiza a diario con los resultados nuevos, así que volver a correr
esto durante el Mundial trae automáticamente los marcadores ya jugados.
"""
from __future__ import annotations

from pathlib import Path
import urllib.request

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"
BASE = "https://raw.githubusercontent.com/martj42/international_results/master"
FILES = ["results.csv", "shootouts.csv", "goalscorers.csv"]


def download(verbose: bool = True) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        url = f"{BASE}/{f}"
        dest = RAW / f
        urllib.request.urlretrieve(url, dest)
        if verbose:
            n = sum(1 for _ in open(dest, encoding="utf-8"))
            print(f"  {f}: {n:,} líneas")


if __name__ == "__main__":
    print("Actualizando datasets desde martj42/international_results...")
    download()
    print("Listo.")
