from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import tempfile
import os
import logging
import shutil
from pathlib import Path

from models_manager import ModelsManager
from supabase_scans import SupabaseIntegrationError, SupabaseScans

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="VoiceShield AI Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize models manager
MODELS_DIR = Path(__file__).parent.parent / "models"
models_manager = ModelsManager(str(MODELS_DIR))
supabase_scans = SupabaseScans()


@app.post("/analyze")
async def analyze_audio(file: UploadFile = File(...)):
    """
    Analyze audio for voice cloning/impersonation risks.
    Accepts multipart/form-data with 'file' field.
    Returns comprehensive risk assessment.
    """
    if not file.content_type or not file.content_type.startswith("audio/"):
        raise HTTPException(status_code=400, detail="File must be audio")
    
    # Save upload to temp file
    suffix = os.path.splitext(file.filename)[1] or ".webm"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name
    
    try:
        result = models_manager.analyze(tmp_path)
        try:
            supabase_scans.insert_scan(file.filename or "upload", result)
        except SupabaseIntegrationError as db_error:
            # A database outage must not discard a completed on-device analysis.
            logger.error("Unable to store scan in Supabase: %s", db_error)
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Analysis error: {e}")
        raise HTTPException(status_code=500, detail=f"Internal analysis error: {str(e)}")
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


@app.post("/enroll")
async def enroll_speaker(file: UploadFile = File(...), name: str = Form("default")):
    """
    Enroll a reference speaker for verification.
    Accepts multipart/form-data with 'file' field and optional 'name'.
    Returns enrollment status.
    """
    if not file.content_type or not file.content_type.startswith("audio/"):
        raise HTTPException(status_code=400, detail="File must be audio")
    
    suffix = os.path.splitext(file.filename)[1] or ".webm"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name
    
    try:
        result = models_manager.enroll_speaker(tmp_path, name)
        return result
    except Exception as e:
        logger.error(f"Enrollment error: {e}")
        raise HTTPException(status_code=500, detail=f"Enrollment failed: {str(e)}")
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


@app.get("/enrolled")
async def list_enrolled():
    """List enrolled speaker names."""
    names = list(models_manager.speaker_verifier.reference_embeddings.keys()) if models_manager.speaker_verifier else []
    return {"enrolled": names}


@app.delete("/enrolled/{name}")
async def delete_enrolled(name: str):
    """Delete an enrolled speaker by name."""
    if not models_manager.speaker_verifier:
        raise HTTPException(status_code=404, detail="Speaker verifier not available")
    if name not in models_manager.speaker_verifier.reference_embeddings:
        raise HTTPException(status_code=404, detail=f"Reference '{name}' not found")
    models_manager.speaker_verifier.clear_reference(name)
    return {"deleted": True, "name": name}


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "service": "VoiceShield AI Backend",
        "models": {
            "deepfake_detector": models_manager.deepfake_detector is not None,
            "speaker_verifier": models_manager.speaker_verifier is not None,
            "anti_spoof": models_manager.antispoof_detector is not None,
            "db": supabase_scans.configured,
        },
    }


@app.get("/history")
async def scan_history(limit: int = 20):
    """Return the newest persisted scans for the dashboard."""
    limit = max(1, min(limit, 100))
    try:
        return {"items": supabase_scans.history(limit)}
    except SupabaseIntegrationError as exc:
        logger.error("Unable to load Supabase scan history: %s", exc)
        raise HTTPException(status_code=503, detail="Scan history is temporarily unavailable") from exc


@app.get("/stats")
async def scan_stats():
    """Return dashboard counts calculated from public.scans."""
    try:
        return supabase_scans.stats()
    except SupabaseIntegrationError as exc:
        logger.error("Unable to load Supabase scan stats: %s", exc)
        raise HTTPException(status_code=503, detail="Scan statistics are temporarily unavailable") from exc


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
