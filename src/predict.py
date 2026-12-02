from io import BytesIO
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Union

import joblib
import librosa
import numpy as np
import pandas as pd

from src.features import extract_segment_features, load_config


class GenrePredictor:
    """
    Carga el modelo entrenado y predice el género musical de un archivo
    o flujo de bytes de audio mediante promedio de probabilidades por segmento.
    """

    def __init__(self, config_path: str = "config/config.yaml") -> None:
        self.config = load_config(config_path)
        model_dir = Path(self.config["paths"]["model_dir"])
        artifact_path = model_dir / "genre_classifier.joblib"

        if not artifact_path.exists():
            raise FileNotFoundError(
                f"No se encontró el modelo en {artifact_path}. "
                "Ejecuta primero 'python -m src.train'."
            )

        artifact = joblib.load(artifact_path)
        self.pipeline = artifact["pipeline"]
        self.label_encoder = artifact["label_encoder"]
        self.feature_columns: List[str] = artifact["feature_columns"]
        self.model_type: str = artifact.get("model_type", "desconocido")

    def predict(
        self, audio_source: Union[str, Path, BinaryIO, BytesIO]
    ) -> Dict[str, Any]:
        """
        Analiza un audio completo y devuelve el género predicho, las probabilidades
        promediadas por género, las predicciones por segmento y la señal cargada.
        """
        audio_cfg = self.config["audio"]
        feat_cfg = self.config["features"]

        sr: int = audio_cfg["sample_rate"]
        seg_duration: float = audio_cfg["segment_duration"]
        overlap: float = audio_cfg.get("hop_overlap", 0.0)
        min_rms: float = audio_cfg.get("min_rms_energy", 0.005)

        # Si recibe un stream en memoria (ej. UploadedFile de Streamlit), reiniciar puntero
        if hasattr(audio_source, "seek"):
            audio_source.seek(0)

        y, _ = librosa.load(audio_source, sr=sr, mono=True)

        samples_per_segment = int(seg_duration * sr)
        step_samples = int(samples_per_segment * (1.0 - overlap))

        if len(y) < samples_per_segment:
            raise ValueError(
                f"El audio es demasiado corto ({len(y) / sr:.2f}s). "
                f"Se requieren al menos {seg_duration}s."
            )

        segment_rows: List[Dict[str, float]] = []
        segment_times: List[float] = []

        for start in range(0, len(y) - samples_per_segment + 1, step_samples):
            segment = y[start : start + samples_per_segment]

            # Ignorar fragmentos en silencio
            if np.sqrt(np.mean(segment**2)) < min_rms:
                continue

            feats = extract_segment_features(
                y=segment,
                sr=sr,
                n_mfcc=feat_cfg["n_mfcc"],
                n_fft=feat_cfg["n_fft"],
                hop_length=feat_cfg["hop_length"],
            )
            segment_rows.append(feats)
            segment_times.append(round(start / sr, 2))

        if not segment_rows:
            raise ValueError(
                "No se detectaron segmentos con suficiente energía de audio (posible archivo en silencio)."
            )

        # Garantizar el mismo orden exacto de columnas usado durante el entrenamiento
        X_infer = pd.DataFrame(segment_rows)[self.feature_columns]

        # Matriz de probabilidades: shape (n_segmentos, n_generos)
        segment_probs = self.pipeline.predict_proba(X_infer)

        # Soft Voting: promedio de probabilidades a lo largo de todos los segmentos
        mean_probs = np.mean(segment_probs, axis=0)
        classes = self.label_encoder.classes_

        best_idx = int(np.argmax(mean_probs))
        predicted_genre = str(classes[best_idx])
        confidence = float(mean_probs[best_idx])

        # Diccionario ordenado de mayor a menor probabilidad
        probabilities = {
            str(genre): float(prob)
            for genre, prob in sorted(
                zip(classes, mean_probs), key=lambda item: item[1], reverse=True
            )
        }

        # Desglose temporal por cada clip evaluado
        timeline_df = pd.DataFrame(segment_probs, columns=classes)
        timeline_df.insert(0, "inicio_seg", segment_times)

        return {
            "predicted_genre": predicted_genre,
            "confidence": confidence,
            "probabilities": probabilities,
            "segments_analyzed": len(segment_rows),
            "timeline": timeline_df,
            "waveform": y,
            "sample_rate": sr,
        }