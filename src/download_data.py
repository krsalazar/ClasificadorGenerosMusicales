from pathlib import Path
import shutil

import kagglehub

from src.features import load_config


def download_and_organize_gtzan(
    config_path: str = "config/config.yaml",
    clean_existing: bool = True,
) -> None:
    """
    Descarga el dataset GTZAN desde Kaggle y organiza las 10 carpetas de géneros
    dentro de data/raw/ listo para ejecutar src/features.py.
    """
    config = load_config(config_path)
    raw_dir = Path(config["paths"]["raw_data"])

    print("Descargando dataset GTZAN (aprox. 1.2 GB)...")
    dataset_path = Path(
        kagglehub.dataset_download("andradaolteanu/gtzan-dataset-music-genre-classification")
    )
    print(f"Archivos descargados en caché: {dataset_path}")

    # Buscar la subcarpeta 'genres_original' que contiene las carpetas por género
    genres_src = None
    for candidate in dataset_path.rglob("genres_original"):
        if candidate.is_dir():
            genres_src = candidate
            break

    if genres_src is None:
        raise FileNotFoundError(
            f"No se encontró la carpeta 'genres_original' dentro de {dataset_path}"
        )

    if clean_existing and raw_dir.exists():
        print(f"Limpiando archivos previos en {raw_dir}...")
        shutil.rmtree(raw_dir)

    raw_dir.mkdir(parents=True, exist_ok=True)

    genre_folders = sorted([d for d in genres_src.iterdir() if d.is_dir()])
    total_files = 0

    for genre_dir in genre_folders:
        dest_genre_dir = raw_dir / genre_dir.name
        dest_genre_dir.mkdir(parents=True, exist_ok=True)

        wav_files = list(genre_dir.glob("*.wav"))
        for wav_file in wav_files:
            # Filtrar archivo corrupto conocido en GTZAN (jazz.00054.wav está truncado/dañado)
            if wav_file.name == "jazz.00054.wav":
                print(f"[OMITIDO] Archivo corrupto conocido en GTZAN: {wav_file.name}")
                continue

            shutil.copy2(wav_file, dest_genre_dir / wav_file.name)
            total_files += 1

    print(
        f"\nOrganización completada: {total_files} pistas distribuidas en "
        f"{len(genre_folders)} géneros dentro de '{raw_dir}'."
    )


if __name__ == "__main__":
    download_and_organize_gtzan()