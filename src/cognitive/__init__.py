"""
Event-Driven Cognitive Vision-Language module for DriveGuard 3D.
Invokes Gemini 2.0 Flash strictly on CRITICAL collision events to minimize latency and token cost.
"""
from .vlm_reasoner import EventDrivenVLMReasoner, CognitiveAssessment

__all__ = ["EventDrivenVLMReasoner", "CognitiveAssessment"]
