from dotenv import load_dotenv
from fastapi import FastAPI, File, UploadFile, HTTPException, Form, Depends, Cookie, Header, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import tempfile
import os
import logging
import shutil
from pathlib import Path
from datetime import datetime, timedelta, timezone
from jose import jwt, JWTError
from passlib.context import CryptContext

from models_manager import ModelsManager
from supabase_scans import SupabaseIntegrationError, SupabaseScans

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Auth configuration
SECRET_KEY = os.getenv("SECRET_KEY", "supersecretkey")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60 * 24  # 24 hours
load_dotenv()
ADMIN_USERNAME = os.getenv("ADMIN_USERNAME", "admin")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "changeme")

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

def get_password_hash(password):
    return pwd_context.hash(password)

ADMIN_PASSWORD_HASH = get_password_hash(ADMIN_PASSWORD)

def verify_password(plain_password, hashed_password):
    return pwd_context.verify(plain_password, hashed_password)

def create_access_token(data: dict, expires_delta: timedelta | None = None):
    to_encode = data.copy()
    if expires_delta:
        expire = datetime.now(timezone.utc) + expires_delta
    else:
        expire = datetime.now(timezone.utc) + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    return encoded_jwt

async def get_current_user(
    token: str = Cookie(None),
    access_token: str = Cookie(None),
    authorization: str = Header(None),
):
    raw = access_token or token
    if not raw and authorization and authorization.startswith("Bearer "):
        raw = authorization.split("Bearer ", 1)[1].strip()
    if not raw:
        return None
    try:
        payload = jwt.decode(raw, SECRET_KEY, algorithms=[ALGORITHM])
        username: str | None = payload.get("sub")
        if username is None:
            return None
    except JWTError:
        return None
    return username

def admin_required(username: str = Depends(get_current_user)):
    if username != ADMIN_USERNAME:
        raise HTTPException(status_code=401, detail="Not authenticated as admin")
    return username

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


@app.get("/")
async def root():
    """Root endpoint providing service status, frontend URL, and documentation links."""
    return {
        "service": "SVARA — Secure Voice Authentication & Risk Analysis",
        "status": "running",
        "version": "1.0.0",
        "frontend": "http://localhost:5500",
        "endpoints": {
            "health": "/health",
            "system_status": "/system-status",
            "docs": "/docs",
            "analyze": "/analyze",
            "enrolled": "/enrolled"
        }
    }


def _is_audio_file(file: UploadFile) -> bool:
    """Validate that upload is an audio file either via content-type or filename extension."""
    if file.content_type and file.content_type.startswith("audio/"):
        return True
    ext = os.path.splitext(file.filename or "")[1].lower()
    return ext in {'.wav', '.mp3', '.m4a', '.ogg', '.webm', '.flac', '.aac', '.wma', '.opus'}


@app.post("/analyze")
async def analyze_audio(file: UploadFile = File(...)):
    """
    Analyze audio for voice cloning/impersonation risks.
    Accepts multipart/form-data with 'file' field.
    Returns comprehensive risk assessment.
    """
    if not _is_audio_file(file):
        raise HTTPException(status_code=400, detail="File must be audio (e.g. WAV, MP3, M4A, OGG, WEBM)")
    
    # Save upload to temp file
    suffix = os.path.splitext(file.filename or "")[1] or ".webm"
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
    if not _is_audio_file(file):
        raise HTTPException(status_code=400, detail="File must be audio (e.g. WAV, MP3, M4A, OGG, WEBM)")
    
    suffix = os.path.splitext(file.filename or "")[1] or ".webm"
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


def _check_ffmpeg() -> bool:
    """Return True if ffmpeg is available on PATH."""
    return shutil.which("ffmpeg") is not None


async def _check_supabase() -> bool:
    """Try a lightweight query to verify Supabase connectivity."""
    if not supabase_scans.configured:
        return False
    try:
        # stats() does a simple select; reuse it
        supabase_scans.stats()
        return True
    except Exception:
        return False


@app.get("/system-status")
async def system_status():
    """Return detailed status of each component."""
    ffmpeg_ok = _check_ffmpeg()
    supabase_ok = await _check_supabase()
    return {
        "backend": "ok",
        "database": "ok" if supabase_scans.configured else "unavailable",
        "deepfake_model": "ok" if models_manager.deepfake_detector is not None else "unavailable",
        "speaker_model": "ok" if models_manager.speaker_verifier is not None else "unavailable",
        "aasist": "ok" if models_manager.antispoof_detector is not None else "unavailable",
        "ffmpeg": "ok" if ffmpeg_ok else "unavailable",
        "supabase_connection": "ok" if await _check_supabase() else "error",
    }


# Authentication endpoints
class LoginForm(BaseModel):
    username: str
    password: str

@app.post("/admin/login")
async def admin_login(form: LoginForm, response: Response):
    if form.username != ADMIN_USERNAME or not verify_password(form.password, ADMIN_PASSWORD_HASH):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    access_token = create_access_token(data={"sub": form.username})
    response.set_cookie(key="access_token", value=access_token, httponly=True, max_age=ACCESS_TOKEN_EXPIRE_MINUTES*60, samesite="lax")
    response.set_cookie(key="token", value=access_token, httponly=True, max_age=ACCESS_TOKEN_EXPIRE_MINUTES*60, samesite="lax")
    return {"message": "Logged in", "token": access_token, "access_token": access_token}

@app.post("/admin/logout")
async def admin_logout(response: Response):
    response.delete_cookie(key="access_token")
    response.delete_cookie(key="token")
    return {"message": "Logged out"}

# Public recent analyses for dashboard (no auth)
@app.get("/recent-analyses")
async def recent_analyses(limit: int = 5):
    limit = max(1, min(limit, 100))
    try:
        return {"items": supabase_scans.history(limit)}
    except SupabaseIntegrationError as exc:
        logger.error("Unable to load recent analyses: %s", exc)
        raise HTTPException(status_code=503, detail="Recent analyses temporarily unavailable") from exc

# Protected scan history (admin only)
@app.get("/history")
async def scan_history(limit: int = 20, current_user: str = Depends(admin_required)):
    """Return the newest persisted scans for the admin dashboard."""
    limit = max(1, min(limit, 100))
    try:
        return {"items": supabase_scans.history(limit)}
    except SupabaseIntegrationError as exc:
        logger.error("Unable to load Supabase scan history: %s", exc)
        raise HTTPException(status_code=503, detail="Scan history is temporarily unavailable") from exc


@app.delete("/history")
async def clear_scan_history(current_user: str = Depends(admin_required)):
    """Clear all scan history from Supabase (admin only)."""
    try:
        count = supabase_scans.clear_history()
        return {"message": "Scan history cleared successfully", "deleted_count": count}
    except SupabaseIntegrationError as exc:
        logger.error("Unable to clear scan history: %s", exc)
        raise HTTPException(status_code=503, detail="Unable to clear scan history") from exc


@app.delete("/history/{scan_id}")
async def delete_single_scan(scan_id: int, current_user: str = Depends(admin_required)):
    """Delete a single scan record by ID (admin only)."""
    try:
        deleted = supabase_scans.delete_scan(scan_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Scan #{scan_id} not found")
        return {"message": f"Scan #{scan_id} deleted successfully", "id": scan_id}
    except SupabaseIntegrationError as exc:
        logger.error("Unable to delete scan #%s: %s", scan_id, exc)
        raise HTTPException(status_code=503, detail=f"Unable to delete scan #{scan_id}") from exc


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
