from pathlib import Path
from tempfile import NamedTemporaryFile

import streamlit as st
from faster_whisper import WhisperModel

#  streamlit run Transcribir.py <--- para ejecutar la app localmente

st.set_page_config(page_title="Transcriptor M4A", layout="centered")


@st.cache_resource
def load_model(model_size: str) -> WhisperModel:
    return WhisperModel(model_size, device="cpu", compute_type="int8")


def save_uploaded_audio(uploaded_file) -> Path:
    suffix = Path(uploaded_file.name).suffix or ".m4a"
    with NamedTemporaryFile(delete=False, suffix=suffix) as temp_audio:
        temp_audio.write(uploaded_file.getbuffer())
        return Path(temp_audio.name)


def transcribe_audio(audio_path: Path, model_size: str, language: str | None) -> str:
    model = load_model(model_size)
    segments, info = model.transcribe(
        str(audio_path),
        language=language,
        beam_size=5,
        vad_filter=True,
    )

    lines = []
    for segment in segments:
        start = format_timestamp(segment.start)
        end = format_timestamp(segment.end)
        lines.append(f"[{start} - {end}] {segment.text.strip()}")

    detected = info.language if info.language else "desconocido"
    header = f"Idioma detectado: {detected}\n\n"
    return header + "\n".join(lines)


def format_timestamp(seconds: float) -> str:
    total = int(seconds)
    hours = total // 3600
    minutes = (total % 3600) // 60
    secs = total % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


st.title("Transcriptor de audio .m4a")

uploaded_file = st.file_uploader("Sube un archivo .m4a", type=["m4a", "mp3", "wav", "mp4"])

model_size = st.selectbox(
    "Modelo",
    ["tiny", "base", "small", "medium", "large-v3"],
    index=1,
    help="Mientras mas grande el modelo, mejor suele transcribir, pero tarda mas.",
)

language_choice = st.selectbox(
    "Idioma",
    ["Detectar automaticamente", "Espanol", "Ingles", "Portugues", "Frances", "Aleman"],
)

language_codes = {
    "Detectar automaticamente": None,
    "Espanol": "es",
    "Ingles": "en",
    "Portugues": "pt",
    "Frances": "fr",
    "Aleman": "de",
}

if uploaded_file and st.button("Transcribir", type="primary"):
    audio_path = save_uploaded_audio(uploaded_file)
    language = language_codes[language_choice]

    try:
        with st.spinner("Transcribiendo audio..."):
            transcript = transcribe_audio(audio_path, model_size, language)

        st.success("Transcripcion completada")
        st.text_area("Texto transcripto", transcript, height=360)
        st.download_button(
            "Descargar .txt",
            transcript,
            file_name=f"{Path(uploaded_file.name).stem}_transcripcion.txt",
            mime="text/plain",
        )
    except Exception as error:
        st.error(f"No se pudo transcribir el audio: {error}")
    finally:
        audio_path.unlink(missing_ok=True)