"""
VoiceShield AI - Models Manager
Loads and manages all ML models for voice analysis.
"""
import os
import sys
import torch
import torchaudio
import torchaudio.functional as F
import tempfile
import logging
import importlib.util
import subprocess
import shutil
from pathlib import Path
from typing import Optional, Tuple, List

logger = logging.getLogger(__name__)

# Add models directory to path for deepfake detector
MODELS_DIR = Path(__file__).parent.parent / "models"
sys.path.insert(0, str(MODELS_DIR))

# Deepfake detection (eliya/forensics_0.3B)
try:
    from model import DeepfakeDetector as DeepfakeDetectorClass
    from safetensors.torch import load_file
    DEEPFAKE_AVAILABLE = True
except ImportError as e:
    logger.warning(f"Deepfake detector not available: {e}")
    DEEPFAKE_AVAILABLE = False

# Speaker verification (SpeechBrain ECAPA-TDNN)
try:
    from speechbrain.inference.speaker import SpeakerRecognition
    from speechbrain.utils.fetching import LocalStrategy
    SPEAKER_VER_AVAILABLE = True
except ImportError as e:
    logger.warning(f"Speaker verification not available: {e}")
    SPEAKER_VER_AVAILABLE = False

# AASIST anti-spoofing
try:
    sys.path.insert(0, str(Path(__file__).parent.parent / "models" / "aasist"))
    from AASIST import Model as AASISTModel
    import json
    AASIST_AVAILABLE = True
except ImportError as e:
    logger.warning(f"AASIST not available: {e}")
    AASIST_AVAILABLE = False


class AudioPreprocessor:
    """Handles audio loading, format conversion, and normalization."""
    
    # Supported extensions by soundfile
    SF_EXTENSIONS = {'.wav', '.flac', '.ogg', '.aiff', '.aif', '.au', '.raw'}
    
    @staticmethod
    def _has_ffmpeg() -> bool:
        return shutil.which("ffmpeg") is not None
    
    @staticmethod
    def _convert_with_ffmpeg(input_path: str, output_path: str, target_sr: int = 16000) -> bool:
        """Convert audio to mono WAV at target_sr using ffmpeg."""
        if not AudioPreprocessor._has_ffmpeg():
            return False
        try:
            cmd = [
                "ffmpeg", "-y", "-i", input_path,
                "-ar", str(target_sr), "-ac", "1",
                "-c:a", "pcm_s16le", output_path
            ]
            result = subprocess.run(cmd, capture_output=True, timeout=30)
            return result.returncode == 0 and os.path.exists(output_path)
        except Exception as e:
            logger.warning(f"ffmpeg conversion failed: {e}")
            return False
    
    @staticmethod
    def load_audio_robust(audio_path: str, target_sr: int = 16000) -> Tuple[torch.Tensor, int]:
        """
        Load audio file with robust format support.
        Returns mono waveform at target_sr.
        Uses soundfile for reliable loading; falls back to ffmpeg conversion for unsupported formats.
        """
        ext = Path(audio_path).suffix.lower()
        
        # If format supported by soundfile, load directly
        if ext in AudioPreprocessor.SF_EXTENSIONS:
            try:
                import soundfile as sf
                waveform_np, orig_sr = sf.read(audio_path, always_2d=True)
                waveform = torch.from_numpy(waveform_np.T).float()
                # Convert to mono
                if waveform.shape[0] > 1:
                    waveform = waveform.mean(dim=0, keepdim=True)
                # Resample if needed
                if orig_sr != target_sr:
                    waveform = F.resample(waveform, orig_sr, target_sr)
                # Normalize
                waveform = waveform / (waveform.abs().max() + 1e-8)
                return waveform.squeeze(0), target_sr
            except Exception as e:
                logger.warning(f"soundfile load failed for {ext}: {e}")
                # fall through to ffmpeg conversion
        
        # For unsupported formats (webm, mp3, m4a, etc.) use ffmpeg to convert to wav
        if AudioPreprocessor._has_ffmpeg():
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_wav:
                wav_path = tmp_wav.name
            try:
                if AudioPreprocessor._convert_with_ffmpeg(audio_path, wav_path, target_sr):
                    import soundfile as sf
                    waveform_np, orig_sr = sf.read(wav_path, always_2d=True)
                    waveform = torch.from_numpy(waveform_np.T).float()
                    if waveform.shape[0] > 1:
                        waveform = waveform.mean(dim=0, keepdim=True)
                    # Already at target_sr due to ffmpeg
                    waveform = waveform / (waveform.abs().max() + 1e-8)
                    os.unlink(wav_path)
                    return waveform.squeeze(0), target_sr
            finally:
                if os.path.exists(wav_path):
                    try:
                        os.unlink(wav_path)
                    except:
                        pass
        
        # If both soundfile and ffmpeg conversion failed, give up with clear error
        raise RuntimeError(f"Failed to load audio {audio_path}: unsupported format or missing ffmpeg")
    
    @staticmethod
    def validate_audio(waveform: torch.Tensor, sr: int, min_duration: float = 0.5) -> Tuple[bool, str]:
        """Validate audio waveform. Returns (is_valid, error_message)."""
        if waveform is None or waveform.numel() == 0:
            return False, "Empty audio data"
        duration = waveform.shape[0] / sr
        if duration < min_duration:
            return False, f"Audio too short: {duration:.2f}s (minimum {min_duration}s)"
        # Check for silence (RMS near zero)
        rms = waveform.pow(2).mean().sqrt().item()
        if rms < 1e-5:
            return False, "Audio appears to be silent"
        return True, ""
    
    @staticmethod
    def prepare_for_deepfake(waveform: torch.Tensor, sr: int, seconds: float = 5.0) -> torch.Tensor:
        """Prepare waveform for deepfake detector (5-second crop/pad)."""
        n = int(seconds * sr)
        cur = waveform.shape[0]
        if cur < n:
            # Repeat pad
            repeats = (n + cur - 1) // cur
            waveform = waveform.repeat(repeats)[:n]
        elif cur > n:
            # Center crop
            start = (cur - n) // 2
            waveform = waveform[start:start + n]
        return waveform
    
    @staticmethod
    def windowed_deepfake(waveform: torch.Tensor, sr: int, window_sec: float = 5.0, hop_sec: float = 2.5) -> List[torch.Tensor]:
        """Split long waveform into overlapping windows for deepfake inference."""
        window_len = int(window_sec * sr)
        hop_len = int(hop_sec * sr)
        windows = []
        cur = 0
        total = waveform.shape[0]
        while cur + window_len <= total:
            windows.append(waveform[cur:cur+window_len])
            cur += hop_len
        # If last window is too short, pad it
        if cur < total:
            last = waveform[cur:]
            if last.shape[0] >= window_len * 0.5:  # at least half window
                # pad
                pad_len = window_len - last.shape[0]
                last = torch.nn.functional.pad(last, (0, pad_len))
                windows.append(last)
        if not windows:
            # fallback to single window (pad or crop)
            windows.append(AudioPreprocessor.prepare_for_deepfake(waveform, sr, window_sec))
        return windows
    
    @staticmethod
    def prepare_for_aasist(waveform: torch.Tensor, sr: int, nb_samp: int = 64600) -> torch.Tensor:
        """Prepare waveform for AASIST (64600 samples = ~4.04s at 16kHz)."""
        cur = waveform.shape[0]
        if cur < nb_samp:
            repeats = (nb_samp + cur - 1) // cur
            waveform = waveform.repeat(repeats)[:nb_samp]
        elif cur > nb_samp:
            start = (cur - nb_samp) // 2
            waveform = waveform[start:start + nb_samp]
        return waveform
    
    @staticmethod
    def get_duration(waveform: torch.Tensor, sr: int) -> float:
        return waveform.shape[0] / sr
    
    @staticmethod
    def prepare_for_deepfake(waveform: torch.Tensor, sr: int, seconds: float = 5.0) -> torch.Tensor:
        """Prepare waveform for deepfake detector (5-second crop/pad)."""
        n = int(seconds * sr)
        cur = waveform.shape[0]
        if cur < n:
            # Repeat pad
            repeats = (n + cur - 1) // cur
            waveform = waveform.repeat(repeats)[:n]
        elif cur > n:
            # Center crop
            start = (cur - n) // 2
            waveform = waveform[start:start + n]
        return waveform
    
    @staticmethod
    def prepare_for_aasist(waveform: torch.Tensor, sr: int, nb_samp: int = 64600) -> torch.Tensor:
        """Prepare waveform for AASIST (64600 samples = ~4.04s at 16kHz)."""
        cur = waveform.shape[0]
        if cur < nb_samp:
            repeats = (nb_samp + cur - 1) // cur
            waveform = waveform.repeat(repeats)[:nb_samp]
        elif cur > nb_samp:
            start = (cur - nb_samp) // 2
            waveform = waveform[start:start + nb_samp]
        return waveform
    
    @staticmethod
    def get_duration(waveform: torch.Tensor, sr: int) -> float:
        return waveform.shape[0] / sr


class DeepfakeDetector:
    """WavLM + AASIST deepfake detector (eliya/forensics_0.3B)."""
    
    def __init__(self, model_path: str):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = None
        self.model_path = model_path
        self._load_model()
    
    def _load_model(self):
        if not DEEPFAKE_AVAILABLE:
            raise RuntimeError("Deepfake detector dependencies not available")
        
        logger.info(f"Loading deepfake detector from {self.model_path}...")
        self.model = DeepfakeDetectorClass().to(self.device).eval()
        state_dict = load_file(self.model_path)
        self.model.load_state_dict(state_dict, strict=False)
        logger.info("Deepfake detector loaded")
    
    @torch.no_grad()
    def predict(self, waveform: torch.Tensor) -> dict:
        """
        Predict deepfake probability for a single ~5-second waveform.
        Args:
            waveform: (T,) tensor at 16kHz, ~5 seconds
        Returns:
            dict with fake_probability, bonafide_score, verdict
        """
        if self.model is None:
            raise RuntimeError("Model not loaded")
        
        # Ensure correct shape: (1, T)
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        waveform = waveform.to(self.device)
        
        logit = self.model(waveform)
        bonafide = torch.sigmoid(logit).item()
        fake = 1.0 - bonafide
        verdict = "FAKE" if fake >= 0.5 else "REAL"
        
        return {
            "fake_probability": fake,
            "bonafide_score": bonafide,
            "verdict": verdict
        }
    
    @torch.no_grad()
    def predict_windowed(self, windows: List[torch.Tensor]) -> dict:
        """
        Predict deepfake probability by averaging over multiple windows.
        Args:
            windows: list of (T,) tensors each ~5 seconds at 16kHz
        Returns:
            dict with averaged fake_probability, bonafide_score, verdict
        """
        if not windows:
            return {"fake_probability": 0.0, "bonafide_score": 1.0, "verdict": "REAL"}
        
        fake_probs = []
        for w in windows:
            if w.dim() == 1:
                w = w.unsqueeze(0)
            w = w.to(self.device)
            logit = self.model(w)
            bonafide = torch.sigmoid(logit).item()
            fake_probs.append(1.0 - bonafide)
        
        avg_fake = sum(fake_probs) / len(fake_probs)
        avg_bonafide = 1.0 - avg_fake
        verdict = "FAKE" if avg_fake >= 0.5 else "REAL"
        
        return {
            "fake_probability": avg_fake,
            "bonafide_score": avg_bonafide,
            "verdict": verdict,
            "windows_analyzed": len(windows)
        }


class SpeakerVerifier:
    """ECAPA-TDNN speaker verification with multiple enrollment support."""
    
    def __init__(self, savedir: str):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = None
        self.savedir = savedir
        self.reference_embeddings: dict[str, torch.Tensor] = {}
        self._load_model()
    
    def _load_model(self):
        if not SPEAKER_VER_AVAILABLE:
            raise RuntimeError("Speaker verification dependencies not available")
        
        logger.info(f"Loading speaker verifier from {self.savedir}...")
        self.model = SpeakerRecognition.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=self.savedir,
            local_strategy=LocalStrategy.COPY
        )
        logger.info("Speaker verifier loaded")
    
    def _load_audio_waveform(self, audio_path: str) -> torch.Tensor:
        """Load audio using soundfile to avoid SpeechBrain path issues on Windows."""
        import soundfile as sf
        waveform_np, sr = sf.read(audio_path, always_2d=True)
        waveform = torch.from_numpy(waveform_np.T).float()
        # Resample to 16kHz if needed
        if sr != 16000:
            waveform = F.resample(waveform, sr, 16000)
        # Convert to mono
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        # Normalize
        waveform = waveform / (waveform.abs().max() + 1e-8)
        return waveform.squeeze(0)  # (T,)
    
    def enroll(self, audio_path: str, name: str = "default") -> dict:
        """Enroll a reference speaker from audio file."""
        waveform = self._load_audio_waveform(audio_path)
        embedding = self.model.encode_batch(waveform.unsqueeze(0))
        self.reference_embeddings[name] = embedding
        return {"enrolled": True, "name": name, "embedding_shape": list(embedding.shape)}
    
    def verify(self, audio_path: str, name: Optional[str] = None) -> dict:
        """Verify audio against enrolled reference(s)."""
        if not self.reference_embeddings:
            return {
                "similarity": None,
                "verified": None,
                "reference_available": False,
                "message": "No reference speaker enrolled. Call /enroll first."
            }
        
        waveform = self._load_audio_waveform(audio_path)
        test_embedding = self.model.encode_batch(waveform.unsqueeze(0))
        
        from torch.nn import CosineSimilarity
        cos = CosineSimilarity(dim=-1)
        
        if name:
            if name not in self.reference_embeddings:
                return {
                    "similarity": None,
                    "verified": None,
                    "reference_available": False,
                    "message": f"Reference '{name}' not found."
                }
            ref_emb = self.reference_embeddings[name]
            similarity = cos(ref_emb, test_embedding).item()
            best_name = name
        else:
            # compare against all, pick best
            best_name = None
            best_sim = -1.0
            for n, ref_emb in self.reference_embeddings.items():
                sim = cos(ref_emb, test_embedding).item()
                if sim > best_sim:
                    best_sim = sim
                    best_name = n
            similarity = best_sim
        
        # Threshold around 0.5-0.6 for verification (tunable)
        verified = similarity >= 0.5
        
        return {
            "similarity": similarity,
            "verified": verified,
            "reference_available": True,
            "matched_reference": best_name
        }
    
    def clear_reference(self, name: Optional[str] = None):
        if name:
            self.reference_embeddings.pop(name, None)
        else:
            self.reference_embeddings.clear()


class AntiSpoofDetector:
    """AASIST anti-spoofing detector (experimental)."""
    
    def __init__(self, model_path: str, config_path: str):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = None
        self.model_path = model_path
        self.config_path = config_path
        self._load_model()
    
    def _load_model(self):
        if not AASIST_AVAILABLE:
            raise RuntimeError("AASIST dependencies not available")
        
        logger.info(f"Loading AASIST from {self.model_path}...")
        with open(self.config_path, 'r') as f:
            import json
            config = json.load(f)
        d_args = config['model_config']
        
        self.model = AASISTModel(d_args).to(self.device).eval()
        state_dict = torch.load(self.model_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(state_dict, strict=False)
        logger.info("AASIST loaded")
    
    @torch.no_grad()
    def predict(self, waveform: torch.Tensor) -> dict:
        """
        Predict spoof probability.
        Args:
            waveform: (T,) tensor at 16kHz
        Returns:
            dict with spoof_probability, bonafide_probability, status
        """
        if self.model is None:
            raise RuntimeError("Model not loaded")
        
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        waveform = waveform.to(self.device)
        
        _, output = self.model(waveform)
        prob = torch.softmax(output, dim=1)
        spoof_prob = prob[0, 0].item()
        bonafide_prob = prob[0, 1].item()
        
        # Diagnostic logging
        logger.info(f"AASIST raw logits: {output.tolist()}")
        logger.info(f"AASIST probs: spoof={spoof_prob:.4f}, bonafide={bonafide_prob:.4f}")
        logger.info(f"AASIST input waveform shape: {waveform.shape}, min={waveform.min().item():.4f}, max={waveform.max().item():.4f}, rms={waveform.pow(2).mean().sqrt().item():.6f}")
        
        return {
            "spoof_probability": spoof_prob,
            "bonafide_probability": bonafide_prob,
            "status": "experimental"
        }


class RiskEngine:
    """
    Transparent risk fusion engine.
    Combines multiple signals into a final risk score and level.
    """
    
    # Default weights (configurable)
    WEIGHTS = {
        "deepfake": 0.55,      # Strongest signal
        "speaker_mismatch": 0.30,  # Strong signal
        "anti_spoof": 0.10,    # Supporting signal (experimental)
        "quality": 0.05        # Confidence adjustment
    }
    
    THRESHOLDS = {
        "LOW": 30,
        "MEDIUM": 55,
        "HIGH": 80,
        # CRITICAL > 80
    }
    
    def __init__(self, weights: Optional[dict] = None):
        self.weights = weights or self.WEIGHTS.copy()
    
    def compute_risk(self, 
                     deepfake_result: dict,
                     speaker_result: dict,
                     antispoof_result: dict,
                     audio_quality: Optional[dict] = None) -> dict:
        """
        Compute overall risk from component results.
        """
        reasons = []
        component_scores = {}
        
        # 1. Deepfake evidence (0-100)
        deepfake_score = deepfake_result.get("fake_probability", 0) * 100
        component_scores["deepfake"] = deepfake_score
        if deepfake_score >= 70:
            reasons.append(f"High deepfake probability ({deepfake_score:.0f}%)")
        elif deepfake_score >= 40:
            reasons.append(f"Elevated deepfake probability ({deepfake_score:.0f}%)")
        
        # 2. Speaker mismatch (0-100)
        if speaker_result.get("reference_available"):
            similarity = speaker_result.get("similarity", 1.0)
            mismatch_score = (1.0 - similarity) * 100
            component_scores["speaker_mismatch"] = mismatch_score
            if mismatch_score >= 70:
                reasons.append(f"Speaker mismatch (similarity {similarity:.2f})")
            elif mismatch_score >= 40:
                reasons.append(f"Speaker similarity below threshold ({similarity:.2f})")
        else:
            component_scores["speaker_mismatch"] = 0
            reasons.append("Speaker verification unavailable (no reference enrolled)")
        
        # 3. Anti-spoofing (experimental) - lower weight
        if antispoof_result.get("status") == "experimental":
            spoof_score = antispoof_result.get("spoof_probability", 0) * 100
            component_scores["anti_spoof"] = spoof_score
            if spoof_score >= 70:
                reasons.append(f"Experimental anti-spoofing indicates spoof ({spoof_score:.0f}%)")
            elif spoof_score >= 40:
                reasons.append(f"Experimental anti-spoofing elevated ({spoof_score:.0f}%)")
        else:
            component_scores["anti_spoof"] = 0
        
        # 4. Audio quality/confidence adjustment
        quality_score = 0
        if audio_quality:
            duration = audio_quality.get("duration", 0)
            if duration < 2.0:
                quality_score = 20
                reasons.append("Short audio duration reduces confidence")
            elif duration < 4.0:
                quality_score = 10
                reasons.append("Moderate audio duration")
        component_scores["quality"] = quality_score
        
        # Weighted combination
        total_score = sum(
            self.weights.get(k, 0) * v 
            for k, v in component_scores.items()
        )
        
        # Determine level
        if total_score >= 80:
            level = "CRITICAL"
        elif total_score >= 55:
            level = "HIGH"
        elif total_score >= 30:
            level = "MEDIUM"
        else:
            level = "LOW"
        
        # Generate recommendation
        recommendations = {
            "LOW": "Voice appears low risk. Proceed normally.",
            "MEDIUM": "Exercise caution. Verify identity before sensitive actions.",
            "HIGH": "High impersonation risk. Perform additional identity verification.",
            "CRITICAL": "Potential voice impersonation detected. Do not authorize sensitive action without independent verification."
        }
        
        return {
            "score": round(total_score, 1),
            "level": level,
            "reasons": reasons if reasons else ["No significant risk factors detected"],
            "recommendation": recommendations[level],
            "component_scores": {k: round(v, 1) for k, v in component_scores.items()}
        }


class ModelsManager:
    """Central manager for all models."""
    
    def __init__(self, models_dir: str):
        self.models_dir = Path(models_dir)
        self.audio_preprocessor = AudioPreprocessor()
        self.deepfake_detector: Optional[DeepfakeDetector] = None
        self.speaker_verifier: Optional[SpeakerVerifier] = None
        self.antispoof_detector: Optional[AntiSpoofDetector] = None
        self.risk_engine = RiskEngine()
        self._initialize_models()
    
    def _initialize_models(self):
        # Deepfake detector
        deepfake_path = self.models_dir / "checkpoint_epoch_5.safetensors"
        if deepfake_path.exists() and DEEPFAKE_AVAILABLE:
            try:
                self.deepfake_detector = DeepfakeDetector(str(deepfake_path))
            except Exception as e:
                logger.error(f"Failed to load deepfake detector: {e}")
        else:
            logger.warning("Deepfake detector model file not found or unavailable")
        
        # Speaker verifier
        speaker_dir = self.models_dir / "spkrec-ecapa-voxceleb"
        if SPEAKER_VER_AVAILABLE:
            try:
                self.speaker_verifier = SpeakerVerifier(str(speaker_dir))
            except Exception as e:
                logger.error(f"Failed to load speaker verifier: {e}")
        else:
            logger.warning("Speaker verifier unavailable")
        
        # Anti-spoof (AASIST)
        aasist_model = self.models_dir / "aasist" / "AASIST.pth"
        aasist_config = self.models_dir / "aasist" / "AASIST.conf"
        if aasist_model.exists() and aasist_config.exists() and AASIST_AVAILABLE:
            try:
                self.antispoof_detector = AntiSpoofDetector(str(aasist_model), str(aasist_config))
            except Exception as e:
                logger.error(f"Failed to load AASIST: {e}")
        else:
            logger.warning("AASIST model files not found or unavailable")
    
    def analyze(self, audio_path: str) -> dict:
        """Run full analysis pipeline on audio file."""
        # Load and preprocess audio
        waveform, sr = self.audio_preprocessor.load_audio_robust(audio_path)
        
        # Validate audio
        valid, err = self.audio_preprocessor.validate_audio(waveform, sr)
        if not valid:
            raise ValueError(err)
        
        duration = self.audio_preprocessor.get_duration(waveform, sr)
        
        # Prepare for each model
        # Deepfake: use windowed inference for longer audio (>10s)
        if duration > 10.0:
            deepfake_windows = self.audio_preprocessor.windowed_deepfake(waveform, sr, window_sec=5.0, hop_sec=2.5)
            if self.deepfake_detector:
                try:
                    deepfake_result = self.deepfake_detector.predict_windowed(deepfake_windows)
                except Exception as e:
                    logger.error(f"Deepfake detection failed: {e}")
                    deepfake_result = {"fake_probability": 0.0, "bonafide_score": 1.0, "verdict": "REAL", "error": str(e)}
            else:
                deepfake_result = {"fake_probability": 0.0, "bonafide_score": 1.0, "verdict": "REAL", "error": "Model unavailable"}
        else:
            deepfake_waveform = self.audio_preprocessor.prepare_for_deepfake(waveform, sr, 5.0)
            if self.deepfake_detector:
                try:
                    deepfake_result = self.deepfake_detector.predict(deepfake_waveform)
                except Exception as e:
                    logger.error(f"Deepfake detection failed: {e}")
                    deepfake_result = {"fake_probability": 0.0, "bonafide_score": 1.0, "verdict": "REAL", "error": str(e)}
            else:
                deepfake_result = {"fake_probability": 0.0, "bonafide_score": 1.0, "verdict": "REAL", "error": "Model unavailable"}
        
        # Speaker verification
        speaker_result = {"similarity": None, "verified": None, "reference_available": False, "message": "Speaker verification unavailable"}
        if self.speaker_verifier:
            try:
                speaker_result = self.speaker_verifier.verify(audio_path)
            except Exception as e:
                logger.error(f"Speaker verification failed: {e}")
                speaker_result = {"similarity": None, "verified": None, "reference_available": False, "error": str(e)}
        
        # Anti-spoof (AASIST)
        aasist_waveform = self.audio_preprocessor.prepare_for_aasist(waveform, sr)
        antispoof_result = {"spoof_probability": 0.0, "bonafide_probability": 1.0, "status": "unavailable"}
        if self.antispoof_detector:
            try:
                antispoof_result = self.antispoof_detector.predict(aasist_waveform)
            except Exception as e:
                logger.error(f"Anti-spoofing failed: {e}")
                antispoof_result = {"spoof_probability": 0.0, "bonafide_probability": 1.0, "status": "error", "error": str(e)}
        
        # Compute risk
        audio_quality = {"duration": duration}
        risk_result = self.risk_engine.compute_risk(
            deepfake_result, speaker_result, antispoof_result, audio_quality
        )
        
        return {
            "deepfake": deepfake_result,
            "speaker_verification": speaker_result,
            "anti_spoof": antispoof_result,
            "risk": risk_result,
            "audio_info": {
                "duration": round(duration, 2),
                "sample_rate": sr
            }
        }
    
    def enroll_speaker(self, audio_path: str, name: str = "default") -> dict:
        """Enroll a reference speaker."""
        if not self.speaker_verifier:
            return {"enrolled": False, "error": "Speaker verifier not available"}
        try:
            return self.speaker_verifier.enroll(audio_path, name)
        except Exception as e:
            logger.error(f"Enrollment failed: {e}")
            return {"enrolled": False, "error": str(e)}
    
    def clear_reference(self):
        if self.speaker_verifier:
            self.speaker_verifier.clear_reference()