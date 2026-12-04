from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier
import yaml


def load_config(config_path: str = "config/config.yaml") -> Dict[str, Any]:
    """Carga la configuración global desde YAML."""
    with open(config_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def get_classifier(model_type: str, num_classes: int, random_state: int):
    """Instancia el clasificador seleccionado en la configuración."""
    if model_type == "random_forest":
        return RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_split=4,
            n_jobs=-1,
            random_state=random_state,
        )
    if model_type == "xgboost":
            if num_classes == 2:
                return XGBClassifier(
                    n_estimators=300,
                    learning_rate=0.05,
                    max_depth=6,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    objective="binary:logistic",
                    eval_metric="logloss",
                    n_jobs=-1,
                    random_state=random_state,
                )
            return XGBClassifier(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.8,
                objective="multi:softprob",
                num_class=num_classes,
                eval_metric="mlogloss",
                n_jobs=-1,
                random_state=random_state,
            )
    
    raise ValueError(f"Modelo no soportado: '{model_type}'. Usa 'xgboost' o 'random_forest'.")


def prepare_data(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, LabelEncoder]:
    """
    Separa características (X), etiquetas codificadas (y) y grupos (song_id).
    """
    metadata_cols = {"song_id", "segment_id", "genre"}
    feature_cols = [col for col in df.columns if col not in metadata_cols]

    X = df[feature_cols].copy()
    groups = df["song_id"].to_numpy()

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df["genre"])

    return X, y, groups, label_encoder


def train_and_evaluate(config_path: str = "config/config.yaml") -> None:
    """
    Ejecuta validación cruzada sin data leakage, entrena el modelo final
    y persiste el pipeline, el codificador de etiquetas y el orden de columnas.
    """
    config = load_config(config_path)
    data_path = Path(config["paths"]["processed_data"])
    model_dir = Path(config["paths"]["model_dir"])
    train_cfg = config.get("training", {})

    model_type = train_cfg.get("model_type", "xgboost")
    n_splits = train_cfg.get("n_splits", 5)
    random_state = train_cfg.get("random_state", 42)

    if not data_path.exists():
        raise FileNotFoundError(
            f"No se encontró {data_path}. Ejecuta primero 'python -m src.features'."
        )

    df = pd.read_parquet(data_path)
    X, y, groups, label_encoder = prepare_data(df)
    num_classes = len(label_encoder.classes_)

    print(f"Dataset cargado: {len(df)} segmentos | {len(np.unique(groups))} canciones | {num_classes} géneros")
    print(f"Evaluando modelo '{model_type}' con StratifiedGroupKFold ({n_splits} folds)...\n")

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    oof_preds = np.zeros_like(y)
    fold_accuracies = []
    fold_f1s = []

    for fold, (train_idx, val_idx) in enumerate(sgkf.split(X, y, groups), start=1):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        # StandardScaler dentro del Pipeline garantiza que cada fold ajuste su propia media/std
        pipeline = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("classifier", get_classifier(model_type, num_classes, random_state)),
            ]
        )

        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_val)
        if preds.ndim > 1:
            preds = np.argmax(preds, axis=1) 
        oof_preds[val_idx] = preds

        acc = accuracy_score(y_val, preds)
        f1 = f1_score(y_val, preds, average="macro")
        fold_accuracies.append(acc)
        fold_f1s.append(f1)
        print(f"Fold {fold} -> Accuracy: {acc:.4f} | Macro F1: {f1:.4f}")

    print("\n--- Resultados Globales Out-Of-Fold (por segmento) ---")
    print(f"Accuracy promedio: {np.mean(fold_accuracies):.4f} ± {np.std(fold_accuracies):.4f}")
    print(f"Macro F1 promedio: {np.mean(fold_f1s):.4f} ± {np.std(fold_f1s):.4f}\n")
    print(
        classification_report(
            y,
            oof_preds,
            target_names=label_encoder.classes_,
            digits=4,
        )
    )

    # Evaluación agregada a nivel canción (votación de probabilidades por song_id)
    song_eval = pd.DataFrame(
        {
            "song_id": groups,
            "true_label": y,
            "pred_label": oof_preds,
        }
    )
    song_grouped = song_eval.groupby("song_id").agg(
        true_label=("true_label", "first"),
        pred_label=("pred_label", lambda s: s.mode().iloc[0]),
    )
    song_acc = accuracy_score(song_grouped["true_label"], song_grouped["pred_label"])
    print(f"Accuracy a nivel canción completa (voto mayoritario): {song_acc:.4f}\n")

    # Entrenamiento del modelo definitivo sobre el 100% de los datos
    print("Entrenando modelo final sobre todo el dataset...")
    final_pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("classifier", get_classifier(model_type, num_classes, random_state)),
        ]
    )
    final_pipeline.fit(X, y)

    # Guardar artefactos en un paquete unificado
    model_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = model_dir / "genre_classifier.joblib"

    artifact = {
        "pipeline": final_pipeline,
        "label_encoder": label_encoder,
        "feature_columns": list(X.columns),
        "model_type": model_type,
    }
    joblib.dump(artifact, artifact_path)
    print(f"Artefacto guardado exitosamente en: {artifact_path}")


if __name__ == "__main__":
    train_and_evaluate()