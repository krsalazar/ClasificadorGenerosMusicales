from pathlib import Path
from typing import Any, Dict, List, Optional
import warnings

import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm
import yaml

# Silenciar advertencias menores de PySoundFile/audioread al leer MP3
warnings.filterwarnings("ignore", category=UserWarning)


def load_config(config_path: str = "config/config.yaml") -> Dict[str, Any]:
    """Carga los parámetros globales desde el archivo YAML."""
    with open(config_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def extract_segment_features(
    y: np.ndarray,
    sr: int,
    n_mfcc: int = 20,
    n_fft: int = 2048,
    hop_length: int = 512,
) -> Dict[str, float]:
    """
    Extrae un vector de características acústicas de un segmento de audio (1D numpy array).
    Calcula media y desviación estándar para capturar la dinámica temporal.
    """
    features: Dict[str, float] = {}

    # 1. Tempo (BPM)
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr, hop_length=hop_length)
    # librosa >= 0.10 devuelve un ndarray de 1 elemento; se convierte a escalar
    features["tempo"] = float(np.squeeze(tempo))

    # 2. Centroide espectral ("brillo" del sonido)
    spectral_centroid = librosa.feature.spectral_centroid(
        y=y, sr=sr, n_fft=n_fft, hop_length=hop_length
    )
    features["spectral_centroid_mean"] = float(np.mean(spectral_centroid))
    features["spectral_centroid_std"] = float(np.std(spectral_centroid))

    # 3. Tasa de cruce por cero (ZCR - útil para percusión/distorsión)
    zcr = librosa.feature.zero_crossing_rate(y=y, frame_length=n_fft, hop_length=hop_length)
    features["zcr_mean"] = float(np.mean(zcr))
    features["zcr_std"] = float(np.std(zcr))

    # 4. Energía RMS (volumen percibido)
    rms = librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop_length)
    features["rms_mean"] = float(np.mean(rms))
    features["rms_std"] = float(np.std(rms))

    # 5. Coeficientes Cepstrales en las Frecuencias de Mel (MFCCs - timbre)
    mfccs = librosa.feature.mfcc(
        y=y, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop_length
    )
    for i in range(n_mfcc):
        features[f"mfcc_{i + 1}_mean"] = float(np.mean(mfccs[i]))
        features[f"mfcc_{i + 1}_std"] = float(np.std(mfccs[i]))

    return features


def process_audio_file(
    file_path: Path,
    genre: str,
    config: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """
    Carga una pista completa, la divide en segmentos fijos y extrae
    las características de cada segmento válido.
    """
    audio_cfg = config["audio"]
    feat_cfg = config["features"]

    sr = audio_cfg["sample_rate"]
    seg_duration = audio_cfg["segment_duration"]
    overlap = audio_cfg.get("hop_overlap", 0.0)
    min_rms = audio_cfg.get("min_rms_energy", 0.005)

    try:
        y, _ = librosa.load(file_path, sr=sr, mono=True)
    except Exception as exc:
        print(f"[ERROR] No se pudo leer {file_path.name}: {exc}")
        return []

    samples_per_segment = int(seg_duration * sr)
    step_samples = int(samples_per_segment * (1.0 - overlap))

    if len(y) < samples_per_segment or step_samples <= 0:
        return []

    rows: List[Dict[str, Any]] = []
    song_id = f"{genre}_{file_path.stem}"  # Identificador único para evitar data leakage

    for seg_idx, start in enumerate(range(0, len(y) - samples_per_segment + 1, step_samples)):
        segment = y[start : start + samples_per_segment]

        # Descartar fragmentos que sean prácticamente silencio (intros/outros vacíos)
        if np.sqrt(np.mean(segment**2)) < min_rms:
            continue

        row = extract_segment_features(
            y=segment,
            sr=sr,
            n_mfcc=feat_cfg["n_mfcc"],
            n_fft=feat_cfg["n_fft"],
            hop_length=feat_cfg["hop_length"],
        )
        row["song_id"] = song_id
        row["segment_id"] = seg_idx
        row["genre"] = genre
        rows.append(row)

    return rows


def build_dataset(config_path: str = "config/config.yaml") -> Optional[pd.DataFrame]:
    """
    Recorre las subcarpetas de géneros en data/raw/, procesa todos los audios
    y guarda el dataset resultante en formato Parquet.
    """
    config = load_config(config_path)
    raw_dir = Path(config["paths"]["raw_data"])
    output_path = Path(config["paths"]["processed_data"])

    if not raw_dir.exists():
        raise FileNotFoundError(f"El directorio de entrada no existe: {raw_dir}")

    supported_exts = {".wav", ".mp3", ".flac", ".ogg"}
    audio_files = [
        p for p in raw_dir.rglob("*") if p.is_file() and p.suffix.lower() in supported_exts
    ]

    if not audio_files:
        print(f"No se encontraron archivos de audio en {raw_dir}")
        return None

    all_rows: List[Dict[str, Any]] = []
    for file_path in tqdm(audio_files, desc="Extrayendo características"):
        genre = file_path.parent.name
        file_rows = process_audio_file(file_path=file_path, genre=genre, config=config)
        all_rows.extend(file_rows)

    df = pd.DataFrame(all_rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)

    print(f"Dataset guardado en {output_path} | Filas: {len(df)} | Columnas: {df.shape[1]}")
    return df


if __name__ == "__main__":
    build_dataset()