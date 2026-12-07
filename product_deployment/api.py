import io
import os
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile

app = FastAPI(title="H-CAST v2 Surgical Triage API", version="2.0.0")
WEIGHTS_DIR = os.environ.get("HCAST_WEIGHTS_DIR", "product_deployment/weights")
_wrapper = None


def get_wrapper():
    global _wrapper
    if _wrapper is None:
        from product_deployment.inference_wrapper import StandaloneTriageDeployment

        _wrapper = StandaloneTriageDeployment(weights_dir=WEIGHTS_DIR)
    return _wrapper


@app.get("/health")
def health_check():
    pth_files = (
        [f for f in os.listdir(WEIGHTS_DIR) if f.endswith(".pth")]
        if os.path.exists(WEIGHTS_DIR)
        else []
    )
    return {"status": "ready", "loaded_pth_weights": pth_files}


@app.post("/predict")
async def predict_ct_volume(file: UploadFile = File(...)):
    if not file.filename.endswith(".npy"):
        raise HTTPException(status_code=400, detail="Only .npy 3D HU volumes are supported.")
    contents = await file.read()
    volume_hu = np.load(io.BytesIO(contents)).astype(np.float32)
    if volume_hu.ndim != 3:
        raise HTTPException(status_code=400, detail=f"Expected 3D volume (D, H, W), got {volume_hu.shape}.")
    wrapper = get_wrapper()
    if not wrapper.predictor.models:
        raise HTTPException(status_code=503, detail="No trained .pth weights loaded in product_deployment/weights.")
    return wrapper.predict(volume_hu)
