from pathlib import Path
import sys

# Asegurar que 'src' sea importable sin importar desde dónde se ejecute Streamlit
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import streamlit as st

from src.predict import GenrePredictor

st.set_page_config(
    page_title="Clasificador de Géneros Musicales",
    page_icon="🎵",
    layout="centered",
)


@st.cache_resource
def load_predictor() -> GenrePredictor:
    """Carga el modelo una única vez en memoria entre interacciones."""
    return GenrePredictor(config_path=str(ROOT_DIR / "config" / "config.yaml"))


def main() -> None:
    st.title("Clasificador de Géneros Musicales")
    st.caption("Extracción acústica con Librosa + Votación de probabilidades por segmento")

    try:
        predictor = load_predictor()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    uploaded_file = st.file_uploader(
        "Sube una pista de audio (.mp3, .wav, .flac, .ogg)",
        type=["mp3", "wav", "flac", "ogg"],
    )

    if uploaded_file is None:
        st.info("Selecciona un archivo de audio para analizar su timbre, ritmo y género.")
        return

    # Reproductor nativo
    st.audio(uploaded_file)

    with st.spinner("Extrayendo MFCCs, centroide espectral, tempo y evaluando segmentos..."):
        try:
            result = predictor.predict(uploaded_file)
        except Exception as exc:
            st.error(f"Error al procesar el audio: {exc}")
            return

    # Métricas principales
    col1, col2, col3 = st.columns(3)
    col1.metric("Género Predicho", result["predicted_genre"].upper())
    col2.metric("Confianza Global", f"{result['confidence'] * 100:.1f}%")
    col3.metric("Clips Analizados", result["segments_analyzed"])

    st.divider()

    # Gráfico de barras con probabilidades promediadas
    st.subheader("Distribución de probabilidades (Soft Voting)")
    prob_df = pd.DataFrame(
        {
            "Género": list(result["probabilities"].keys()),
            "Probabilidad (%)": [p * 100 for p in result["probabilities"].values()],
        }
    ).set_index("Género")
    st.bar_chart(prob_df)

    # Forma de onda submuestreada para renderizado fluido
    st.subheader("Forma de onda analizada")
    waveform = result["waveform"]
    sr = result["sample_rate"]
    step = max(1, len(waveform) // 2000)
    downsampled = waveform[::step]
    time_axis = np.linspace(0, len(waveform) / sr, num=len(downsampled))
    wave_df = pd.DataFrame({"Amplitud": downsampled}, index=np.round(time_axis, 2))
    st.line_chart(wave_df, height=180)

    # Desglose segmento por segmento en un acordeón opcional
    with st.expander("Ver evolución de probabilidades por segmento"):
        timeline_display = result["timeline"].copy()
        genre_cols = [c for c in timeline_display.columns if c != "inicio_seg"]
        timeline_display[genre_cols] = (timeline_display[genre_cols] * 100).round(1)
        st.dataframe(timeline_display, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()