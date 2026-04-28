# =========================
# Imports
# =========================
import os
import numpy as np
import librosa
import tensorflow as tf
import tensorflow_hub as hub
import openl3
import joblib

# =========================
# Paths
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "artifacts", "model.h5")
SCALER_PATH = os.path.join(BASE_DIR, "artifacts", "scaler.pkl")
ENCODER_PATH = os.path.join(BASE_DIR, "artifacts", "label_encoder.pkl")

# =========================
# Load artifacts once
# =========================
print("🔄 Loading model and artifacts...")

model = tf.keras.models.load_model(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
le = joblib.load(ENCODER_PATH)

print("✅ Model loaded successfully!")

# =========================
# Lazy load VGGish
# =========================
vggish_model = None

def get_vggish():
    global vggish_model
    if vggish_model is None:
        print("🔄 Loading VGGish model...")
        vggish_model = hub.load("https://tfhub.dev/google/vggish/1")
        print("✅ VGGish loaded!")
    return vggish_model

# =========================
# Constants (MATCH TRAINING)
# =========================
SAMPLE_RATE = 16000
DURATION = 5
TARGET_LEN = SAMPLE_RATE * DURATION

# =========================
# Feature Extraction (MATCH TRAINING EXACTLY)
# =========================
def extract_features(audio, sr):

    # ⚠️ SAME AS TRAINING (IMPORTANT)
    if len(audio) < TARGET_LEN:
        audio = np.pad(audio, (0, TARGET_LEN - len(audio)))
    else:
        audio = audio[:TARGET_LEN]

    # =========================
    # VGGish
    # =========================
    vggish = get_vggish()
    vggish_emb = vggish(audio)

    if len(vggish_emb.shape) > 1:
        vggish_feat = tf.reduce_mean(vggish_emb, axis=0).numpy()
    else:
        vggish_feat = vggish_emb.numpy()

    # =========================
    # OpenL3 (EXACT SAME AS TRAINING)
    # =========================
    emb, _ = openl3.get_audio_embedding(
        audio,
        sr,
        content_type="env",
        input_repr="mel256",
        embedding_size=512
    )

    openl3_feat = np.mean(emb, axis=0)

    # =========================
    # Merge
    # =========================
    return np.concatenate([vggish_feat, openl3_feat])

# =========================
# Prediction function
# =========================
def predict_audio(file_path):

    print(f"\n🎧 Processing: {file_path}")

    try:
        audio, sr = librosa.load(file_path, sr=SAMPLE_RATE)

        features = extract_features(audio, sr)

        # scale
        features = scaler.transform([features])

        # predict
        pred = model.predict(features, verbose=0)

        class_id = np.argmax(pred)
        label = le.inverse_transform([class_id])[0]
        confidence = float(np.max(pred))

        print(f"✅ Prediction: {label}")
        print(f"📊 Confidence: {confidence:.4f}")

        return {
            "label": label,
            "confidence": confidence
        }

    except Exception as e:
        print(f"❌ Error: {e}")
        return None

# =========================
# Test run
# =========================
if __name__ == "__main__":

    test_file = os.path.join(BASE_DIR, "test.wav")

    result = predict_audio(test_file)

    print("\n🎯 Final Result:", result)