"""Script opcional para validar que los TXT se puedan leer correctamente.
Ejecutar desde la raíz del proyecto con: python scripts/preparar_datos.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
META_FILE = DATA_DIR / "estaciones_metadata.csv"
OUT_FILE = DATA_DIR / "datos_meteorologicos_limpios.csv"


def main():
    meta = pd.read_csv(META_FILE)
    frames = []
    for _, row in meta.iterrows():
        file_path = DATA_DIR / row["archivo"]
        df = pd.read_csv(
            file_path,
            sep=r"\s+",
            header=None,
            names=["anio", "mes", "dia", "precipitacion", "tmax", "tmin"],
            engine="python",
        )
        df["codigo"] = row["codigo"]
        df["estacion"] = row["estacion"]
        df["departamento"] = row["departamento"]
        df["lat"] = row["lat"]
        df["lon"] = row["lon"]
        frames.append(df)

    df = pd.concat(frames, ignore_index=True)
    df["fecha"] = pd.to_datetime(dict(year=df["anio"], month=df["mes"], day=df["dia"]), errors="coerce")
    df = df.dropna(subset=["fecha"])

    for col in ["precipitacion", "tmax", "tmin"]:
        df.loc[df[col] == -99.9, col] = np.nan
    df.loc[df["precipitacion"] < 0, "precipitacion"] = np.nan

    for col in ["precipitacion", "tmax", "tmin"]:
        df[col] = (
            df[col]
            .fillna(df.groupby(["codigo", "mes"])[col].transform("median"))
            .fillna(df.groupby("codigo")[col].transform("median"))
            .fillna(df[col].median())
        )

    df.to_csv(OUT_FILE, index=False)
    print(f"Archivo generado: {OUT_FILE}")
    print(f"Registros: {len(df):,}")
    print(f"Estaciones: {df['estacion'].nunique()}")


if __name__ == "__main__":
    main()
