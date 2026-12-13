"""Bounded training probes for timing, memory, and attention dispatch."""

from .benchmark import ProfileConfig, ProfileResult, profile_training

__all__ = ["ProfileConfig", "ProfileResult", "profile_training"]
