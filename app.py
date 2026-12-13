import os, tempfile
import numpy as np
import joblib, librosa
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from tensorflow.keras.models import load_model

# Mêmes paramètres que dans le notebook
SR, DURATION, N_MFCC, OFFSET = 22050, 3, 40, 0.5
EMOJI = {"neutral": "😐", "calm": "😌", "happy": "😄", "sad": "😢",
         "angry": "😠", "fearful": "😨", "disgust": "🤢", "surprised": "😲"}

st.set_page_config(page_title="Speech Emotion Recognition", page_icon="🎙️")

@st.cache_resource
def load_all():
    prep = joblib.load("ser_preprocessing.joblib")
    files = {"LSTM": "ser_lstm.keras", "CNN 1D": "ser_cnn.keras"}
    models = {n: load_model(f, compile=False) for n, f in files.items() if os.path.exists(f)}
    return prep["mu"], prep["sd"], prep["emotions"], models

MU, SD, EMOTIONS, MODELS = load_all()
LABELS = [EMOTIONS[i] for i in range(1, 9)]

def extract(path):
    y, sr = librosa.load(path, sr=SR, duration=DURATION, offset=OFFSET)
    y = librosa.util.fix_length(y, size=SR * DURATION)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC).T      # (130, 40)
    return y, mfcc, ((mfcc - MU) / SD)[np.newaxis, ...]

st.title("🎙️ Reconnaissance d'émotion à partir de la voix")
st.caption("Le modèle analyse 3 secondes d'audio (à partir de 0,5 s).")

model_name = st.radio("Modèle", list(MODELS), horizontal=True)
tab1, tab2 = st.tabs(["🎤 Enregistrer", "📁 Charger un fichier"])
with tab1:
    rec = st.audio_input("Enregistre ta voix")
with tab2:
    up = st.file_uploader("Fichier audio", type=["wav", "mp3", "ogg", "flac"])

audio = rec or up
if audio is not None:
    st.audio(audio)
    if st.button("Analyser", type="primary"):
        suffix = os.path.splitext(getattr(audio, "name", "a.wav"))[1] or ".wav"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(audio.getvalue())
        y, mfcc, x = extract(tmp.name)
        probs = MODELS[model_name].predict(x, verbose=0)[0]
        top = LABELS[int(probs.argmax())]

        st.header(f"{EMOJI[top]} {top.capitalize()} ({probs.max():.0%})")
        df = pd.DataFrame({"Probabilité": probs}, index=[f"{EMOJI[l]} {l}" for l in LABELS])
        st.bar_chart(df)

        fig, ax = plt.subplots(1, 2, figsize=(11, 3))
        ax[0].plot(np.arange(len(y)) / SR, y, lw=0.6, color="#6C5CE7")
        ax[0].set_title("Forme d'onde"); ax[0].set_xlabel("Temps (s)")
        im = ax[1].imshow(mfcc.T, aspect="auto", origin="lower", cmap="magma")
        ax[1].set_title("MFCC"); fig.colorbar(im, ax=ax[1]); fig.tight_layout()
        st.pyplot(fig)

st.caption("Entraîné sur RAVDESS (acteurs en studio) : moins fiable sur une voix spontanée ou bruitée.")
