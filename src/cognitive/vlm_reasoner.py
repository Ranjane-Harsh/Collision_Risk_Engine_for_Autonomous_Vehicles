"""
Event-Driven Multimodal Cognitive Reasoner for DriveGuard 3D.
Integrates Gemini 2.0 Flash as a true Vision-Language Model (VLM) by sending both
the camera frame image and 3D spatial/TTC telemetry ONLY when a CRITICAL frame is flagged.
Includes cooldown debouncing, Pydantic schema validation, and deterministic offline fallback.
"""
import json
import os
import warnings
from typing import Any, Dict, List, Optional
import cv2
import numpy as np
from pydantic import BaseModel, Field
from src.risk.collision_engine import CollisionRiskAssessment


class CognitiveAssessment(BaseModel):
    """
    Validated structured cognitive output serialized alongside every frame's metadata.
    Uses Pydantic to enforce consistent schema even when parsing generative model outputs.
    """
    triggered: bool = Field(
        default=False,
        description="True when frame is CRITICAL and VLM reasoning was invoked; False on dormant SAFE/WARNING frames."
    )
    source: str = Field(
        default="dormant",
        description="Origin of the assessment: 'gemini_vlm', 'cached_cooldown', 'fallback_physics', or 'dormant'."
    )
    scene_summary: str = Field(
        default="",
        description="Concise 1-2 sentence description of the critical driving hazard and traffic context."
    )
    vru_hazard_check: str = Field(
        default="None in critical conflict.",
        description="Assessment of Vulnerable Road Users (pedestrians, cyclists, motorcyclists) in the corridor."
    )
    visual_cues_observed: str = Field(
        default="Not evaluated.",
        description="Visual context visible in the image (brake lights, turn indicators, crosswalks, weather)."
    )
    counterfactual_risk: str = Field(
        default="No imminent collision predicted.",
        description="What collision outcome will unfold in 1.5-2.0 seconds if no evasive maneuver occurs."
    )
    recommended_action: str = Field(
        default="Maintain normal lane control.",
        description="Actionable control advice (emergency braking, lateral avoidance, speed moderation)."
    )
    primary_threat_id: Optional[int] = Field(
        default=None,
        description="Track ID of the highest-priority obstacle driving the assessment."
    )


class EventDrivenVLMReasoner:
    """
    Multimodal Gemini 2.0 Flash VLM analyzer governed by an event-driven CRITICAL trigger
    and threat-aware cooldown debouncing.
    """

    SYSTEM_INSTRUCTION = """You are an expert Autonomous Vehicle Safety AI Analyst.
You are given a forward dashcam image along with calibrated 3D spatial and ISO 15623 TTC telemetry
for a frame flagged as CRITICAL collision risk.

Inspect BOTH the visual image (brake lights, pedestrian posture/gaze, lane lines, weather, occlusions)
AND the metric 3D telemetry (Z distance, X lateral offset, v_rel closing speed, TTC).

Return ONLY a valid JSON object matching this exact schema:
{
  "scene_summary": "1-2 sentence summary combining visual context and 3D hazard geometry",
  "vru_hazard_check": "Explicit check on pedestrians, cyclists, or motorcyclists in/near the path",
  "visual_cues_observed": "Specific visual indicators from the image (brake lights, turn signals, shadows, wet road)",
  "counterfactual_risk": "What happens within 1.5-2.0 seconds if no braking or steering occurs",
  "recommended_action": "Specific immediate vehicle control response (AEB braking, lateral steer clearance)"
}"""

    def __init__(
        self,
        model_name: str = "gemini-2.0-flash",
        api_key_env: str = "GEMINI_API_KEY",
        cooldown_frames: int = 5,
        temperature: float = 0.1,
        max_output_tokens: int = 350,
    ):
        """
        Initializes the Event-Driven VLM Reasoner and configures Gemini if an API key exists.

        Args:
            model_name: Gemini multimodal model identifier (e.g., 'gemini-2.0-flash').
            api_key_env: Environment variable name storing the Gemini API key.
            cooldown_frames: Minimum frames between fresh API calls for the same threat ID.
            temperature: Sampling temperature (low for deterministic safety reasoning).
            max_output_tokens: Token cap on JSON response length.
        """
        self.model_name = model_name
        self.api_key_env = api_key_env
        self.cooldown_frames = max(1, int(cooldown_frames))
        self.temperature = float(temperature)
        self.max_output_tokens = int(max_output_tokens)

        # Debouncing state so continuous critical frames do not spam the API for the exact same threat
        self.last_called_frame: Optional[int] = None
        self.last_threat_id: Optional[int] = None
        self.last_assessment: Optional[CognitiveAssessment] = None

        self.model = None
        self.client_ready = False
        self._init_client()

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "EventDrivenVLMReasoner":
        """
        Factory constructor building EventDrivenVLMReasoner from config.yaml dictionary.
        Uses safe defaults if the optional 'cognitive' section is omitted.

        Args:
            config: Parsed YAML configuration dictionary.

        Returns:
            Configured EventDrivenVLMReasoner instance.
        """
        c_cfg = config.get("cognitive", {})
        return cls(
            model_name=str(c_cfg.get("model_name", "gemini-2.0-flash")),
            api_key_env=str(c_cfg.get("api_key_env_var", "GEMINI_API_KEY")),
            cooldown_frames=int(c_cfg.get("cooldown_frames", 5)),
            temperature=float(c_cfg.get("temperature", 0.1)),
            max_output_tokens=int(c_cfg.get("max_output_tokens", 350)),
        )

    def _init_client(self) -> None:
        """
        Lazily initializes the Gemini GenerativeModel when an API key is configured.
        Avoids heavy SDK imports or exceptions when running purely offline.
        """
        api_key = os.getenv(self.api_key_env)
        if not api_key:
            self.client_ready = False
            return

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                import google.generativeai as genai

            genai.configure(api_key=api_key)
            self.model = genai.GenerativeModel(
                model_name=self.model_name,
                system_instruction=self.SYSTEM_INSTRUCTION,
            )
            self.client_ready = True
        except Exception:
            self.model = None
            self.client_ready = False

    def _should_invoke_api(
        self,
        frame_idx: int,
        primary_threat_id: Optional[int],
    ) -> bool:
        """
        Determines whether a CRITICAL frame warrants a fresh VLM call or can reuse
        the cached critical assessment from the immediate cooldown window.

        Triggers a fresh call when:
          1. No prior critical call has been made yet.
          2. The highest-priority threat track ID has changed (new hazard emerged).
          3. Enough frames (>= cooldown_frames) have elapsed since the last API call.

        Args:
            frame_idx: Current processed frame index.
            primary_threat_id: Track ID of the primary threat in the current frame.

        Returns:
            True if a fresh VLM evaluation should execute, False if cache is valid.
        """
        if self.last_assessment is None or self.last_called_frame is None:
            return True

        # Always re-evaluate immediately if a different obstacle becomes the primary threat
        if primary_threat_id != self.last_threat_id:
            return True

        elapsed_frames = frame_idx - self.last_called_frame
        return elapsed_frames >= self.cooldown_frames

    @staticmethod
    def _bgr_to_pil(frame_bgr: np.ndarray) -> Any:
        """
        Converts an OpenCV BGR uint8 image array into an RGB PIL Image
        compatible with Gemini's multimodal content API.

        Args:
            frame_bgr: (H, W, 3) BGR image array.

        Returns:
            PIL.Image.Image in RGB format.
        """
        from PIL import Image
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        return Image.fromarray(frame_rgb)

    def _build_telemetry_prompt(
        self,
        frame_idx: int,
        timestamp_ms: float,
        assessments: List[CollisionRiskAssessment],
        risk_summary: Dict[str, Any],
    ) -> str:
        """
        Formats top priority 3D spatial and TTC metrics into a compact structured prompt
        sent alongside the visual frame.

        Args:
            frame_idx: Current frame index.
            timestamp_ms: Frame timestamp in milliseconds.
            assessments: Priority-sorted list of CollisionRiskAssessment objects.
            risk_summary: Aggregated frame risk summary dictionary.

        Returns:
            Structured text prompt string summarizing the critical threats.
        """
        # Focus VLM context on up to top 5 highest-risk objects to keep prompt crisp
        top_objects = []
        for a in assessments[:5]:
            ttc_val = round(a.ttc_seconds, 2) if np.isfinite(a.ttc_seconds) else None
            top_objects.append({
                "track_id": a.track_id,
                "class": a.class_name,
                "risk_level": a.risk_level,
                "corridor_zone": a.corridor_zone,
                "forward_z_m": a.distance_z_m,
                "lateral_x_m": a.lateral_x_m,
                "closing_speed_m_s": a.v_rel_m_s,
                "lateral_speed_m_s": a.v_lat_m_s,
                "ttc_seconds": ttc_val,
                "is_cutting_in": a.is_cutting_in,
                "depth_confidence": a.depth_confidence,
                "reason": a.risk_reason,
            })

        payload = {
            "frame_idx": frame_idx,
            "timestamp_ms": round(timestamp_ms, 1),
            "critical_count": risk_summary.get("critical_count", 0),
            "warning_count": risk_summary.get("warning_count", 0),
            "min_ttc_s": risk_summary.get("min_ttc_s"),
            "top_obstacles_camera_frame": top_objects,
        }
        return (
            "Analyze the attached front-camera driving frame alongside this calibrated 3D telemetry.\n"
            f"Telemetry JSON:\n{json.dumps(payload, indent=2)}"
        )

    def _parse_json_response(
        self,
        raw_text: str,
        primary_threat_id: Optional[int],
    ) -> CognitiveAssessment:
        """
        Strips optional Markdown code fences from the model response and validates
        all fields against the CognitiveAssessment Pydantic schema.

        Args:
            raw_text: Raw text returned by the Gemini model.
            primary_threat_id: Track ID of the primary hazard in the frame.

        Returns:
            Validated CognitiveAssessment instance with source='gemini_vlm'.
        """
        cleaned = raw_text.strip()
        # Strip ```json ... ``` wrappers if the model includes them
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            cleaned = "\n".join(lines).strip()

        parsed = json.loads(cleaned)
        return CognitiveAssessment(
            triggered=True,
            source="gemini_vlm",
            scene_summary=str(parsed.get("scene_summary", "")),
            vru_hazard_check=str(parsed.get("vru_hazard_check", "None observed.")),
            visual_cues_observed=str(parsed.get("visual_cues_observed", "Not specified.")),
            counterfactual_risk=str(parsed.get("counterfactual_risk", "")),
            recommended_action=str(parsed.get("recommended_action", "")),
            primary_threat_id=primary_threat_id,
        )

    def _build_dormant_assessment(
        self,
        risk_summary: Dict[str, Any],
    ) -> CognitiveAssessment:
        """
        Returns a zero-latency dormant assessment for SAFE and WARNING frames
        so API tokens are conserved strictly for CRITICAL safety events.

        Args:
            risk_summary: Aggregated frame risk summary dictionary.

        Returns:
            CognitiveAssessment with triggered=False and source='dormant'.
        """
        highest = risk_summary.get("highest_risk_level", "SAFE")
        warn_count = risk_summary.get("warning_count", 0)
        primary_id = risk_summary.get("primary_threat_id")

        if highest == "WARNING":
            summary = f"Monitoring {warn_count} warning-level obstacle(s); no critical AEB threshold breached."
            action = "Cover brake, maintain safe gap, and monitor obstacle trajectory."
        else:
            summary = "Driving corridor nominal; all tracked road users within safe margins."
            action = "Maintain cruising speed and lane centering."

        return CognitiveAssessment(
            triggered=False,
            source="dormant",
            scene_summary=summary,
            vru_hazard_check="No VRU in immediate critical conflict.",
            visual_cues_observed="Skipped (event-driven VLM dormant on non-critical frames).",
            counterfactual_risk="Corridor remains clear over immediate 1.5s horizon.",
            recommended_action=action,
            primary_threat_id=primary_id,
        )

    def _build_fallback_assessment(
        self,
        assessments: List[CollisionRiskAssessment],
        risk_summary: Dict[str, Any],
    ) -> CognitiveAssessment:
        """
        Generates a deterministic, physics-grounded CognitiveAssessment when a CRITICAL
        frame occurs offline, without an API key, or during a network/rate-limit failure.

        Args:
            assessments: Priority-sorted list of CollisionRiskAssessment objects.
            risk_summary: Aggregated frame risk summary dictionary.

        Returns:
            Validated CognitiveAssessment with source='fallback_physics'.
        """
        threat = assessments[0] if assessments else None
        primary_id = risk_summary.get("primary_threat_id")

        if threat is None:
            return self._build_dormant_assessment(risk_summary)

        ttc_str = f"{threat.ttc_seconds:.2f}s" if np.isfinite(threat.ttc_seconds) else "immediate proximity"
        vru_classes = {"person", "bicycle", "motorcycle"}

        if threat.class_name.lower() in vru_classes:
            vru_check = (
                f"CRITICAL VRU ALERT: Track #{threat.track_id} ({threat.class_name}) "
                f"detected at Z={threat.distance_z_m:.1f}m, X={threat.lateral_x_m:+.1f}m."
            )
        else:
            vru_check = "Primary critical threat is a motorized vehicle; monitor road edges for VRUs."

        cutin_note = " via active lateral cut-in" if threat.is_cutting_in else ""
        summary = (
            f"Critical collision hazard with {threat.class_name} (ID #{threat.track_id}) "
            f"at {threat.distance_z_m:.1f}m ahead (X={threat.lateral_x_m:+.1f}m), "
            f"closing at {threat.v_rel_m_s:.1f} m/s{cutin_note}."
        )
        counterfactual = (
            f"High probability of impact within {ttc_str} if ego vehicle continues along current vector."
        )
        action = (
            f"Apply immediate emergency braking (AEB); primary threat reason: {threat.risk_reason}."
        )

        return CognitiveAssessment(
            triggered=True,
            source="fallback_physics",
            scene_summary=summary,
            vru_hazard_check=vru_check,
            visual_cues_observed="Offline deterministic telemetry mode (no live VLM image query).",
            counterfactual_risk=counterfactual,
            recommended_action=action,
            primary_threat_id=primary_id,
        )

    def analyze_frame(
        self,
        frame_idx: int,
        timestamp_ms: float,
        frame_bgr: Optional[np.ndarray],
        assessments: List[CollisionRiskAssessment],
        risk_summary: Dict[str, Any],
    ) -> CognitiveAssessment:
        """
        Main event-driven cognitive entry point called once per processed frame.
        Only queries Gemini 2.0 Flash when `risk_summary['is_critical_frame']` is True
        and the cooldown debouncer permits a new call.

        Args:
            frame_idx: Processed frame index.
            timestamp_ms: Frame timestamp in milliseconds.
            frame_bgr: Resized BGR frame image for visual VLM inspection (optional in tests).
            assessments: Priority-sorted list of per-object CollisionRiskAssessment results.
            risk_summary: Output dictionary from CollisionRiskEngine.summarize_frame_risk().

        Returns:
            Validated CognitiveAssessment Pydantic model.
        """
        # 1. Event-driven gate: skip VLM entirely on SAFE / WARNING frames
        if not risk_summary.get("is_critical_frame", False):
            return self._build_dormant_assessment(risk_summary)

        primary_threat_id = risk_summary.get("primary_threat_id")

        # 2. Cooldown debounce: reuse cached critical rationale if same threat is active within window
        if not self._should_invoke_api(frame_idx, primary_threat_id) and self.last_assessment is not None:
            return self.last_assessment.model_copy(update={"source": "cached_cooldown"})

        # 3. Multimodal Gemini 2.0 Flash API invocation (if API key configured)
        if self.client_ready and self.model is not None:
            try:
                prompt_text = self._build_telemetry_prompt(frame_idx, timestamp_ms, assessments, risk_summary)
                contents: List[Any] = [prompt_text]
                if frame_bgr is not None:
                    contents.append(self._bgr_to_pil(frame_bgr))

                response = self.model.generate_content(
                    contents,
                    generation_config={
                        "temperature": self.temperature,
                        "max_output_tokens": self.max_output_tokens,
                        "response_mime_type": "application/json",
                    },
                )
                assessment = self._parse_json_response(response.text, primary_threat_id)
                self.last_called_frame = frame_idx
                self.last_threat_id = primary_threat_id
                self.last_assessment = assessment
                return assessment
            except Exception:
                # Isolate network/API errors cleanly so the pipeline never crashes
                pass

        # 4. Deterministic physics fallback if offline or API error occurred
        fallback = self._build_fallback_assessment(assessments, risk_summary)
        self.last_called_frame = frame_idx
        self.last_threat_id = primary_threat_id
        self.last_assessment = fallback
        return fallback
