import os
import io
import base64
from typing import Tuple

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import numpy as np
from PIL import Image
import cv2
import tensorflow as tf

# Config (use environment variables)
MODEL_PATH = os.getenv("MODEL_PATH", "model.h5")  # path to your .h5 model file in the container
CONV_LAYER_NAME = os.getenv("CONV_LAYER_NAME", "block14_sepconv2_act")
INPUT_SIZE = int(os.getenv("INPUT_SIZE", 128))

app = FastAPI(title="TB Detection API")

# Allow CORS from all origins (or set to your Vercel URL)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # change to ["https://your-vercel-app.vercel.app"] in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model at startup
try:
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    print("Model loaded:", MODEL_PATH)
except Exception as e:
    model = None
    print("Warning: model not loaded at startup:", e)


def preprocess_image_pil(img_pil: Image.Image, size: int = INPUT_SIZE) -> np.ndarray:
    img = img_pil.convert("RGB")
    img = img.resize((size, size))
    arr = np.asarray(img).astype("float32") / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr


def make_sharp_gradcam(model, img_array: np.ndarray, conv_layer_name: str = CONV_LAYER_NAME) -> np.ndarray:
    """Return heatmap as 2D numpy float array (0..1)."""
    grad_model = tf.keras.models.Model(
        inputs=[model.inputs],
        outputs=[model.get_layer(conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        # Assume binary sigmoid output -> select the tuberculosis logit/prob
        # If your model outputs shape (1,1) sigmoid for TB prob, use predictions[:,0]
        # If you have multi-class, adjust accordingly.
        loss = predictions[:, 0]

    grads = tape.gradient(loss, conv_outputs)[0]  # (H, W, channels)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1))
    conv_outputs = conv_outputs[0]  # (H, W, channels)

    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)
    heatmap = np.maximum(heatmap, 0)
    denom = tf.math.reduce_max(heatmap) + 1e-8
    heatmap /= denom
    heatmap_np = heatmap.numpy()
    return heatmap_np


def overlay_heatmap_on_image(original_img: np.ndarray, heatmap: np.ndarray) -> np.ndarray:
    """Overlay heatmap (0..1) on original RGB image and return RGB overlay numpy."""
    h, w = original_img.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (w, h))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)  # BGR
    overlay = cv2.addWeighted(cv2.cvtColor(original_img, cv2.COLOR_RGB2BGR), 0.6, heatmap_color, 0.4, 0)
    overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
    return overlay_rgb


def pil_to_rgb_np(pil_img: Image.Image) -> np.ndarray:
    return np.asarray(pil_img.convert("RGB"))


def encode_image_to_base64_png(img_np: np.ndarray) -> str:
    """Encode an RGB numpy image to base64 PNG data URI."""
    pil_img = Image.fromarray(img_np.astype("uint8"))
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    byte_im = buf.getvalue()
    base64_str = base64.b64encode(byte_im).decode("utf-8")
    return f"data:image/png;base64,{base64_str}"


class PredictResponse(BaseModel):
    label: str
    confidence: float  # 0..100
    heatmap: str  # data URI (base64 png)


@app.post("/predict", response_model=PredictResponse)
async def predict(file: UploadFile = File(...)):
    global model
    if model is None:
        # attempt to load if not loaded (helps for platforms that copy model later)
        try:
            model = tf.keras.models.load_model(MODEL_PATH, compile=False)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Model not available: {e}")

    # read file
    contents = await file.read()
    try:
        pil_img = Image.open(io.BytesIO(contents))
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file")

    orig_np = pil_to_rgb_np(pil_img)
    input_array = preprocess_image_pil(pil_img, size=INPUT_SIZE)

    # prediction
    preds = model.predict(input_array, verbose=0)
    # adjust depending on your model's output shape:
    # If model returns probability of TB at index 0: prob = preds[0][0]
    try:
        prob = float(preds[0][0])
    except Exception:
        # fallback: if softmax with two classes
        if preds.shape[-1] == 2:
            prob = float(preds[0][1])  # assume index 1 is Tuberculosis
        else:
            prob = float(np.max(preds[0]))

    label = "Tuberculosis" if prob > 0.5 else "Normal"
    confidence = prob if label == "Tuberculosis" else 1.0 - prob
    confidence_pct = float(confidence * 100.0)

    # Grad-CAM
    try:
        heatmap = make_sharp_gradcam(model, input_array, conv_layer_name=CONV_LAYER_NAME)
        overlay = overlay_heatmap_on_image(orig_np, heatmap)
        heatmap_b64 = encode_image_to_base64_png(overlay)
    except Exception as e:
        # If Grad-CAM fails, still return prediction with empty heatmap
        heatmap_b64 = ""
        print("Grad-CAM error:", e)

    return PredictResponse(label=label, confidence=confidence_pct, heatmap=heatmap_b64)
