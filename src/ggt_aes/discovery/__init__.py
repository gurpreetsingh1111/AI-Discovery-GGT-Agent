"""LLM-free discovery scientist agent: dataset profiling, pre-registration, experiments, audit."""
from .config import DiscoveryConfig
from .runner import run_discovery

__all__ = ["DiscoveryConfig", "run_discovery"]
