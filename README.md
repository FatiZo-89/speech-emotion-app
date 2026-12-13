# 🎙️ Speech Emotion Recognition

Detects a person's emotion from their voice using MFCC features and deep learning (LSTM / 1D-CNN), trained on the RAVDESS dataset.

**Live demo**:[https://materials-experimental-adventure-glossary.trycloudflare.com/]

## Features
- Record your voice with the microphone or upload an audio file
- Predicts 8 emotions: neutral, calm, happy, sad, angry, fearful, disgust, surprised
- Shows probabilities for each emotion, the waveform and the MFCC
- Lets you choose between the LSTM and the 1D-CNN model

## Dataset
[RAVDESS](https://www.kaggle.com/datasets/uwrfkaggler/ravdess-emotional-speech-audio): 1,440 speech recordings by 24 professional actors.
Train / validation / test split **by actor** (actors 1-16 / 17-20 / 21-24) to avoid data leakage.

## Method
1. Audio loaded at 22,050 Hz, 3 seconds per clip (starting at 0.5 s)
2. 40 MFCC extracted per clip → input shape (130, 40)
3. Normalization with training-set mean and standard deviation
4. Models compared: Random Forest (baseline), LSTM, 1D-CNN

## Results
| Model | Accuracy | F1 macro |
|---|---|---|
| Random Forest (baseline) |0.450  | 0.408 |
| LSTM | 0.367  | 0.323 |
| 1D-CNN | 0.438 | 0.399 |

## Run locally
```bash
git clone https://github.com/[FatiZo-89]/speech-emotion-app.git
cd speech-emotion-app
pip install -r requirements.txt
streamlit run app.py
```

## Limitations
The model is trained on acted speech in North American English, so it may be less accurate on spontaneous, noisy or non-English speech.

## Tech stack
Python, TensorFlow/Keras, librosa, scikit-learn, Streamlit

## Author
Fatima Zahra Essaidi: www.linkedin.com/in/fatima-zahra-essaidi-1750b2339
