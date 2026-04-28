from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
import shutil
import os
import uuid
import logging

from inference import predict_audio

# =========================
# App setup
# =========================
app = FastAPI(
    title="Audio Classification API",
    version="1.0"
)

# =========================
# Logging
# =========================
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("audio-api")

# =========================
# Health check
# =========================
@app.get("/")
def home():
    return {
        "status": "running",
        "message": "Audio Classification API 🚀"
    }

# =========================
# Predict endpoint
# =========================
@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    # =========================
    # Validate input
    # =========================
    allowed_extensions = (".wav", ".mp3", ".ogg")

    filename = file.filename.lower()

    if not filename.endswith(allowed_extensions):
        raise HTTPException(
            status_code=400,
            detail="Only audio files (.wav, .mp3, .ogg) are supported"
        )

    # =========================
    # Unique temp file
    # =========================
    temp_file = f"temp_{uuid.uuid4()}.wav"

    try:
        logger.info(f"Received file: {file.filename}")

        # Save file safely
        with open(temp_file, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # =========================
        # Prediction
        # =========================
        result = predict_audio(temp_file)

        if result is None:
            raise HTTPException(
                status_code=500,
                detail="Model prediction failed"
            )

        logger.info(f"Prediction success: {result}")

        # =========================
        # Clean response (Flutter-ready)
        # =========================
        return JSONResponse(
            content={
                "success": True,
                "label": str(result["label"]),
                "confidence": float(round(result["confidence"], 4))
            }
        )

    except HTTPException as he:
        # re-raise known errors
        raise he

    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}")

        raise HTTPException(
            status_code=500,
            detail="Internal server error during prediction"
        )

    finally:
        # =========================
        # Cleanup (always safe)
        # =========================
        if os.path.exists(temp_file):
            os.remove(temp_file)