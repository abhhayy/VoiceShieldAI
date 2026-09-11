"""Small, dependency-free client for the public.scans Supabase table.

The API key is deliberately read on the server only.  It must never be sent to
the browser, particularly because the configured key can bypass RLS policies.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


class SupabaseIntegrationError(RuntimeError):
    """Raised when Supabase cannot service a request."""


def _load_env_file(path: Path) -> None:
    """Load missing environment variables from backend/.env without dotenv."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


class SupabaseScans:
    def __init__(self) -> None:
        _load_env_file(Path(__file__).with_name(".env"))
        self.url = os.getenv("SUPABASE_URL", "").rstrip("/")
        self.key = os.getenv("SUPABASE_SECRET_KEY", "")

    @property
    def configured(self) -> bool:
        return bool(self.url and self.key)

    def _request(
        self,
        method: str,
        query: dict[str, str] | None = None,
        payload: dict[str, Any] | None = None,
        prefer: str | None = None,
    ) -> tuple[Any, dict[str, str]]:
        if not self.configured:
            raise SupabaseIntegrationError("Supabase is not configured")
        endpoint = f"{self.url}/rest/v1/scans"
        if query:
            endpoint = f"{endpoint}?{urlencode(query, safe=',.*()') }"
        headers = {
            "apikey": self.key,
            "Authorization": f"Bearer {self.key}",
            "Accept": "application/json",
        }
        body = None
        if payload is not None:
            body = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if prefer:
            headers["Prefer"] = prefer
        request = Request(endpoint, data=body, headers=headers, method=method)
        try:
            with urlopen(request, timeout=10) as response:
                raw = response.read().decode("utf-8")
                return (json.loads(raw) if raw else None, dict(response.headers.items()))
        except HTTPError as exc:
            # PostgREST errors are safe to report, but never include credentials.
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise SupabaseIntegrationError(f"Supabase returned HTTP {exc.code}: {detail}") from exc
        except URLError as exc:
            raise SupabaseIntegrationError(f"Cannot reach Supabase: {exc.reason}") from exc

    def insert_scan(self, filename: str, result: dict[str, Any]) -> None:
        deepfake = result.get("deepfake", {})
        speaker = result.get("speaker_verification", {})
        risk = result.get("risk", {})
        audio = result.get("audio_info", {})
        anti_spoof = result.get("anti_spoof", {})
        level = risk.get("level") or ("CRITICAL" if (risk.get("score", 0) >= 80) else ("HIGH" if (risk.get("score", 0) >= 55) else ("MEDIUM" if (risk.get("score", 0) >= 30) else "LOW")))
        action = "BLOCK" if level in ("CRITICAL", "HIGH") else ("FLAG" if level == "MEDIUM" else "ALLOW")
        row = {
            "filename": filename,
            "duration": audio.get("duration"),
            "deepfake_probability": deepfake.get("fake_probability"),
            "deepfake_verdict": deepfake.get("verdict"),
            "speaker_similarity": speaker.get("similarity") if speaker.get("reference_available") else None,
            "speaker_verified": speaker.get("verified", False),
            "anti_spoof_score": anti_spoof.get("spoof_probability"),
            "risk_score": risk.get("score"),
            "risk_level": level,
            "recommended_action": action,
        }
        self._request("POST", payload=row, prefer="return=minimal")

    def history(self, limit: int) -> list[dict[str, Any]]:
        data, _ = self._request(
            "GET",
            query={
                "select": "*",
                "order": "created_at.desc",
                "limit": str(limit),
            },
        )
        return data or []

    def stats(self) -> dict[str, Any]:
        data, _ = self._request("GET", query={"select": "created_at,deepfake_verdict,risk_level,risk_score"})
        rows = data or []
        total = len(rows)
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        threats = sum(1 for row in rows if row.get("deepfake_verdict") == "FAKE")
        genuine = sum(1 for row in rows if row.get("deepfake_verdict") == "REAL")
        critical = sum(1 for row in rows if row.get("risk_level") == "CRITICAL")
        high = sum(1 for row in rows if row.get("risk_level") == "HIGH")
        medium = sum(1 for row in rows if row.get("risk_level") == "MEDIUM")
        low = sum(1 for row in rows if row.get("risk_level") == "LOW")
        high_risk = critical + high
        avg_risk = round(sum(float(r.get("risk_score") or 0) for r in rows) / total, 1) if total else 0.0
        today_scans = sum(1 for r in rows if (r.get("created_at") or "").startswith(today))
        return {
            "total": total,
            "threats": threats,
            "high_risk": high_risk,
            "genuine": genuine,
            "critical": critical,
            "high": high,
            "medium": medium,
            "low": low,
            "avg_risk": avg_risk,
            "today_scans": today_scans,
        }

    def clear_history(self) -> int:
        """Delete all scans from the public.scans table."""
        data, _ = self._request(
            "DELETE",
            query={"id": "gt.0"},
            prefer="return=representation",
        )
        return len(data) if isinstance(data, list) else 0

    def delete_scan(self, scan_id: int) -> bool:
        """Delete a single scan from the public.scans table."""
        data, _ = self._request(
            "DELETE",
            query={"id": f"eq.{scan_id}"},
            prefer="return=representation",
        )
        return bool(data)

