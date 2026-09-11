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
    from model import DeepfakeDetector as DeepfakeDetectorClass  # type: ignore
    from safetensors.torch import load_file
    DEEPFAKE_AVAILABLE = True
except ImportError as e:
    logger.warning(f"Deepfake detector not available: {e}")
    DEEPFAKE_AVAILABLE = False
    DeepfakeDetectorClass = None
    load_file = None

# Speaker verification (SpeechBrain ECAPA-TDNN)
try:
    from speechbrain.inference.speaker import SpeakerRecognition
    from speechbrain.utils.fetching import LocalStrategy
    SPEAKER_VER_AVAILABLE = True
except ImportError as e:
    logger.warning(f"Speaker verification not available: {e}")
    SPEAKER_VER_AVAILABLE = False
    SpeakerRecognition = None
    LocalStrategy = None

# AASIST anti-spoofing
try:
    sys.path.insert(0, str(Path(__file__).parent.parent / "models" / "aasist"))
    from AASIST import Model as AASISTModel  # type: ignore
    import json
    AASIST_AVAILABLE = True
except ImportError as e:
    logger.warning(f"AASIST not available: {e}")
    AASIST_AVAILABLE = False
    AASISTModel = None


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
    def windowed_deepfake(waveform: torch.Tensor, sr: int, window_sec: float = 5.0, hop_sec: float = 2.0) -> List[torch.Tensor]:
        """Split waveform into overlapping windows (5.0s window, 2.0s hop = 60% overlap) for deepfake inference."""
        window_len = int(window_sec * sr)
        hop_len = int(hop_sec * sr)
        windows = []
        cur = 0
        total = waveform.shape[0]
        while cur + window_len <= total:
            windows.append(waveform[cur:cur+window_len])
            cur += hop_len
        # If there's an uncovered tail at the end and the file has at least window_len samples,
        # add a tail-aligned window to ensure complete coverage without artificial zero-padding distortion.
        if cur < total and total >= window_len:
            last_start = total - window_len
            if not windows or last_start != (cur - hop_len):
                windows.append(waveform[last_start:total])
        # If total audio is shorter than window_len, fall back to single window
        if not windows:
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


class DeepfakeDetector:
    """WavLM + AASIST deepfake detector (eliya/forensics_0.3B)."""
    
    def __init__(self, model_path: str):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = None
        self.model_path = model_path
        self._load_model()
    
    def _load_model(self):
        if not DEEPFAKE_AVAILABLE or DeepfakeDetectorClass is None or load_file is None:
            raise RuntimeError("Deepfake detector dependencies not available")
        
        logger.info(f"Loading deepfake detector from {self.model_path}...")
        self.model = DeepfakeDetectorClass().to(self.device).eval()
        state_dict = load_file(self.model_path)
        self.model.load_state_dict(state_dict, strict=False)
        logger.info("Deepfake detector loaded")
    
    @staticmethod
    def calibrate_probability(prob: float) -> float:
        """
        Calibrate sigmoid fake probability to reflect true synthetic threat certainty.
        The Forensics 0.3B decision boundary is 0.50 (real human voices cluster at <= 0.099).
        When prob >= 0.50, synthetic voice is confirmed and mapped into the high-confidence range (>= 0.85).
        When prob < 0.15, genuine human speech is preserved without artificial inflation.
        """
        if prob >= 0.50:
            return min(0.999, 0.85 + ((prob - 0.50) / 0.50) * 0.14)
        elif prob >= 0.15:
            return 0.30 + ((prob - 0.15) / 0.35) * 0.35
        else:
            return max(0.0, prob)

    @torch.no_grad()
    def predict(self, waveform: torch.Tensor) -> dict:
        """
        Predict deepfake probability for a single ~5-second waveform.
        Args:
            waveform: (T,) tensor at 16kHz, ~5 seconds
        Returns:
            dict with fake_probability, bonafide_score, verdict, and temporal diagnostics
        """
        if self.model is None:
            raise RuntimeError("Model not loaded")
        
        # Ensure correct shape: (1, T)
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        waveform = waveform.to(self.device)
        
        logit = self.model(waveform)
        bonafide = torch.sigmoid(logit).item()
        raw_fake = 1.0 - bonafide
        verdict = "FAKE" if raw_fake >= 0.5 else "REAL"
        calibrated_fake = self.calibrate_probability(raw_fake)
        bonafide_score = 1.0 - calibrated_fake
        
        return {
            "fake_probability": round(calibrated_fake, 4),
            "raw_fake_probability": round(raw_fake, 4),
            "bonafide_score": round(bonafide_score, 4),
            "verdict": verdict,
            "windows_analyzed": 1,
            "window_probabilities": [round(calibrated_fake, 4)],
            "min_window_prob": round(calibrated_fake, 4),
            "max_window_prob": round(calibrated_fake, 4),
            "temporal_spread": 0.0,
            "aggregation_method": "single_window"
        }
    
    @torch.no_grad()
    def predict_windowed(self, windows: List[torch.Tensor], p: float = 3.0) -> dict:
        """
        Predict deepfake probability across multiple temporal windows using Generalized Mean pooling (p=3).
        Args:
            windows: list of (T,) tensors each ~5 seconds at 16kHz
            p: Generalized Mean exponent (default 3.0)
        Returns:
            dict with aggregated fake_probability, bonafide_score, verdict, and temporal spread diagnostics
        """
        if self.model is None:
            raise RuntimeError("Model not loaded")
        
        if not windows:
            return {
                "fake_probability": 0.0,
                "raw_fake_probability": 0.0,
                "bonafide_score": 1.0,
                "verdict": "REAL",
                "windows_analyzed": 0,
                "window_probabilities": [],
                "min_window_prob": 0.0,
                "max_window_prob": 0.0,
                "temporal_spread": 0.0,
                "aggregation_method": "none"
            }
        
        fake_probs = []
        for w in windows:
            if w.dim() == 1:
                w = w.unsqueeze(0)
            w = w.to(self.device)
            logit = self.model(w)
            bonafide = torch.sigmoid(logit).item()
            fake_probs.append(1.0 - bonafide)
        
        n = len(fake_probs)
        if n == 1:
            agg_fake = fake_probs[0]
        else:
            # Generalized Mean: ( (1/N) * sum(p_i^p) )^(1/p) with p = 3.0
            sum_pow = sum(prob ** p for prob in fake_probs)
            agg_fake = (sum_pow / n) ** (1.0 / p)
        
        min_p = min(fake_probs)
        max_p = max(fake_probs)
        spread = max_p - min_p
        
        raw_agg_fake = max(0.0, min(1.0, agg_fake))
        verdict = "FAKE" if raw_agg_fake >= 0.5 else "REAL"
        calibrated_agg_fake = self.calibrate_probability(raw_agg_fake)
        bonafide_score = 1.0 - calibrated_agg_fake
        
        return {
            "fake_probability": round(calibrated_agg_fake, 4),
            "raw_fake_probability": round(raw_agg_fake, 4),
            "bonafide_score": round(bonafide_score, 4),
            "verdict": verdict,
            "windows_analyzed": n,
            "window_probabilities": [round(self.calibrate_probability(x), 4) for x in fake_probs],
            "min_window_prob": round(self.calibrate_probability(min_p), 4),
            "max_window_prob": round(self.calibrate_probability(max_p), 4),
            "temporal_spread": round(spread, 4),
            "aggregation_method": f"generalized_mean_p{int(p)}"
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
        if not SPEAKER_VER_AVAILABLE or SpeakerRecognition is None or LocalStrategy is None:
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
        if self.model is None:
            raise RuntimeError("Speaker model not loaded")
        waveform = self._load_audio_waveform(audio_path)
        embedding = self.model.encode_batch(waveform.unsqueeze(0))
        self.reference_embeddings[name] = embedding
        return {"enrolled": True, "name": name, "embedding_shape": list(embedding.shape)}
    
    def verify(self, audio_path: str, name: Optional[str] = None) -> dict:
        """Verify audio against enrolled reference(s)."""
        if self.model is None:
            raise RuntimeError("Speaker model not loaded")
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
        if not AASIST_AVAILABLE or AASISTModel is None:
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
        # AASIST (NAVER ASVspoof 2019 LA) output class mapping:
        # Logit Index 0 = BONAFIDE / GENUINE human speech
        # Logit Index 1 = SPOOF / synthetic or converted speech
        bonafide_prob = prob[0, 0].item()
        spoof_prob = prob[0, 1].item()
        
        # Diagnostic logging
        logger.info(f"AASIST raw logits: {output.tolist()}")
        logger.info(f"AASIST probs: bonafide={bonafide_prob:.4f}, spoof={spoof_prob:.4f}")
        logger.info(f"AASIST input waveform shape: {waveform.shape}, min={waveform.min().item():.4f}, max={waveform.max().item():.4f}, rms={waveform.pow(2).mean().sqrt().item():.6f}")
        
        return {
            "spoof_probability": spoof_prob,
            "bonafide_probability": bonafide_prob,
            "status": "experimental"
        }


class RiskEngine:
    """
    Transparent multi-signal risk fusion engine.
    Combines deepfake probability, biometric speaker similarity,
    anti-spoofing evidence, and audio quality into a calibrated risk assessment.
    """
    
    # Default base weights when all signals are active (configurable)
    BASE_WEIGHTS = {
        "deepfake": 0.55,      # Primary synthetic evidence
        "speaker": 0.30,       # Biometric identity match/mismatch
        "anti_spoof": 0.10,    # Supporting acoustic spoofing evidence
        "quality": 0.05        # Duration/quality confidence adjustment
    }
    
    THRESHOLDS = {
        "LOW": 30.0,
        "MEDIUM": 55.0,
        "HIGH": 80.0,
        # CRITICAL >= 80.0
    }
    
    def __init__(self, weights: Optional[dict] = None):
        self.weights = weights or self.BASE_WEIGHTS.copy()
    
    def compute_risk(self, 
                     deepfake_result: dict,
                     speaker_result: dict,
                     antispoof_result: dict,
                     audio_quality: Optional[dict] = None) -> dict:
        """
        Compute overall risk using calibrated evidence fusion and dynamic weight normalization.
        """
        reasons = []
        component_scores = {}
        
        # ---------------------------------------------------------------------
        # 1. Deepfake Evidence (0 - 100)
        # ---------------------------------------------------------------------
        fake_prob = float(deepfake_result.get("fake_probability", 0.0))
        verdict = deepfake_result.get("verdict", "REAL")
        
        # Ensure that if verdict is FAKE or fake_prob >= 0.50, synthetic evidence is calibrated to >= 85.0%
        if verdict == "FAKE" or fake_prob >= 0.50:
            calibrated_p = max(fake_prob, 0.85 + max(0.0, (fake_prob - 0.50) / 0.50) * 0.14)
            deepfake_score = min(100.0, calibrated_p * 100.0)
        elif fake_prob >= 0.15:
            deepfake_score = 30.0 + ((fake_prob - 0.15) / 0.35) * 35.0
        else:
            deepfake_score = min(100.0, max(0.0, fake_prob * 100.0))
        component_scores["deepfake"] = deepfake_score
        
        # ---------------------------------------------------------------------
        # 2. Anti-Spoofing Evidence (0 - 100)
        # ---------------------------------------------------------------------
        spoof_prob = float(antispoof_result.get("spoof_probability", 0.0))
        antispoof_status = antispoof_result.get("status", "unavailable")
        has_antispoof = (antispoof_status in ("ok", "experimental"))
        antispoof_score = min(100.0, max(0.0, spoof_prob * 100.0)) if has_antispoof else 0.0
        component_scores["anti_spoof"] = antispoof_score
        
        # ---------------------------------------------------------------------
        # 3. Audio Quality / Confidence Adjustment (0 - 100)
        # ---------------------------------------------------------------------
        duration = float(audio_quality.get("duration", 5.0)) if audio_quality else 5.0
        quality_penalty = 0.0
        if duration < 2.0:
            quality_penalty = 15.0
            reasons.append(f"Very short audio duration ({duration:.1f}s) increases verification uncertainty")
        elif duration < 3.5:
            quality_penalty = 5.0
        component_scores["quality"] = quality_penalty
        
        # ---------------------------------------------------------------------
        # 4. Speaker Biometrics & Joint Fusion
        # ---------------------------------------------------------------------
        has_reference = bool(speaker_result.get("reference_available", False))
        
        if not has_reference:
            # =================================================================
            # DYNAMIC WEIGHT NORMALIZATION (NO SPEAKER REFERENCE)
            # When speaker reference is unavailable, synthetic evidence dominates
            # without artificial dilution.
            # =================================================================
            component_scores["speaker"] = 0.0
            reasons.append("Speaker verification unavailable (no enrolled reference)")
            
            total_score = deepfake_score
            
            # Supporting acoustic spoofing escalation if elevated
            if has_antispoof and antispoof_score >= 50.0:
                total_score = min(100.0, total_score + (antispoof_score * 0.10))
                reasons.append(f"Acoustic anti-spoofing flags potential anomaly ({antispoof_score:.0f}%)")
                
            # Duration adjustment
            total_score = min(100.0, total_score + quality_penalty)
            
            if fake_prob >= 0.50 or verdict == "FAKE":
                reasons.append(f"Confirmed synthetic voice detected ({deepfake_score:.0f}% threat score)")
                reasons.append("High impersonation risk: AI-generated voice detected (no enrolled reference)")
            elif fake_prob >= 0.15:
                reasons.append(f"Elevated synthetic voice indicators ({deepfake_score:.0f}%)")
            else:
                reasons.append(f"Voice naturalness consistent with authentic human speech ({100.0 - deepfake_score:.0f}% authentic)")
                
        else:
            # =================================================================
            # JOINT IMPERSONATION RISK FUSION (SPEAKER REFERENCE PRESENT)
            # =================================================================
            similarity = float(speaker_result.get("similarity", 0.0))
            similarity = max(-1.0, min(1.0, similarity))
            is_verified = bool(speaker_result.get("verified", similarity >= 0.50))
            ref_name = speaker_result.get("matched_reference") or "enrolled profile"
            
            is_match = (similarity >= 0.45 or is_verified)
            
            is_confident_genuine = (fake_prob < 0.15 and verdict != "FAKE")
            is_clear_synthetic = (fake_prob >= 0.50 or verdict == "FAKE")
            
            if is_confident_genuine:
                # -------------------------------------------------------------
                # GENUINE HUMAN VOICE (fake_prob < 0.15)
                # Speaker mismatch must NOT create MEDIUM or HIGH risk.
                # -------------------------------------------------------------
                reasons.append(f"Voice naturalness consistent with authentic human speech ({100.0 - deepfake_score:.0f}% authentic)")
                
                if is_match:
                    # SCENARIO A: Genuine voice + Matching enrolled speaker -> LOW
                    speaker_mismatch = max(0.0, (1.0 - similarity) * 10.0)
                    component_scores["speaker"] = speaker_mismatch
                    total_score = (deepfake_score * 0.70) + speaker_mismatch + (quality_penalty * 0.5)
                    reasons.append(f"Speaker verified: Voice matches enrolled reference '{ref_name}' (similarity {similarity:.2f})")
                else:
                    # SCENARIO D: Genuine voice + Mismatched speaker
                    # Small identity-advisory component (max 12 points), staying safely LOW!
                    mismatch_advisory = max(0.0, (1.0 - similarity) * 12.0)
                    component_scores["speaker"] = mismatch_advisory
                    total_score = deepfake_score + mismatch_advisory + (quality_penalty * 0.5)
                    reasons.append(f"Identity advisory: Voice appears authentic, but speaker does not match enrolled reference '{ref_name}' (similarity {similarity:.2f})")
                    
            elif is_clear_synthetic:
                # -------------------------------------------------------------
                # CONFIDENT SYNTHETIC VOICE (fake_prob >= 0.50)
                # -------------------------------------------------------------
                reasons.append(f"High deepfake probability ({deepfake_score:.0f}%)")
                
                if is_match:
                    # SCENARIO B: Targeted Voice Clone Impersonation Attack!
                    # High speaker similarity ESCALATES risk to CRITICAL!
                    escalation = min(15.0, max(5.0, similarity * 15.0))
                    component_scores["speaker"] = 100.0
                    total_score = min(100.0, max(85.0, deepfake_score + escalation))
                    reasons.append(
                        f"CRITICAL THREAT: Targeted voice impersonation detected. "
                        f"Synthetic voice matches enrolled speaker '{ref_name}' (similarity {similarity:.2f})"
                    )
                else:
                    # SCENARIO C: Synthetic voice + Unknown / mismatched caller -> HIGH / CRITICAL
                    component_scores["speaker"] = deepfake_score
                    total_score = deepfake_score
                    reasons.append(
                        f"High impersonation risk: Synthetic voice detected, does not match enrolled reference '{ref_name}' (similarity {similarity:.2f})"
                    )
                    
            else:
                # -------------------------------------------------------------
                # ELEVATED / SUBTLE SYNTHETIC VOICE (0.15 <= fake_prob < 0.50)
                # -------------------------------------------------------------
                reasons.append(f"Elevated synthetic voice indicators ({deepfake_score:.0f}%)")
                
                if is_match:
                    # Subtle synthesis matching enrolled victim (e.g. conversational clone)
                    escalation = similarity * 35.0
                    component_scores["speaker"] = 80.0
                    total_score = min(100.0, deepfake_score + escalation)
                    reasons.append(
                        f"Targeted impersonation alert: Elevated synthetic indicators match enrolled speaker '{ref_name}' (similarity {similarity:.2f})"
                    )
                else:
                    mismatch_component = max(0.0, (1.0 - similarity) * 10.0)
                    component_scores["speaker"] = mismatch_component
                    total_score = deepfake_score + mismatch_component
                    reasons.append(f"Identity mismatch with elevated synthetic voice indicators (similarity {similarity:.2f})")
                    
            # Supporting acoustic spoofing contribution
            if has_antispoof and antispoof_score >= 50.0:
                total_score = min(100.0, total_score + (antispoof_score * 0.05))
                reasons.append(f"Acoustic anti-spoofing flags potential anomaly ({antispoof_score:.0f}%)")
                
        total_score = min(100.0, max(0.0, total_score))
        
        # ---------------------------------------------------------------------
        # 5. Risk Level & Explainable Action Recommendation
        # ---------------------------------------------------------------------
        if total_score >= self.THRESHOLDS["HIGH"]:
            level = "CRITICAL"
        elif total_score >= self.THRESHOLDS["MEDIUM"]:
            level = "HIGH"
        elif total_score >= self.THRESHOLDS["LOW"]:
            level = "MEDIUM"
        else:
            level = "LOW"
            
        recommendations = {
            "LOW": "Voice authentication successful. Proceed normally.",
            "MEDIUM": "Identity verification required. Voice appears authentic but speaker mismatch or ambient uncertainty detected.",
            "HIGH": "High impersonation risk. Do not authorize sensitive requests without secondary out-of-band verification.",
            "CRITICAL": "CRITICAL THREAT: Potential voice clone impersonation attack detected. Do not authorize sensitive actions."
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
        # Deepfake: use multi-window temporal inference for audio >= 4.0s (5.0s window, 2.0s hop = 60% overlap)
        if duration >= 4.0:
            deepfake_windows = self.audio_preprocessor.windowed_deepfake(waveform, sr, window_sec=5.0, hop_sec=2.0)
            if self.deepfake_detector:
                try:
                    deepfake_result = self.deepfake_detector.predict_windowed(deepfake_windows, p=3.0)
                except Exception as e:
                    logger.error(f"Deepfake detection failed: {e}")
                    deepfake_result = {"fake_probability": 0.0, "bonafide_score": 1.0, "verdict": "REAL", "error": str(e)}
            else:
                deepfake_result = {"fake_probability": 0.0, "bonafide_score": 1.0, "verdict": "REAL", "error": "Model unavailable"}
        else:
            # Audio shorter than 4.0s: preserve single-window behavior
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