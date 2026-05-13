"""Evidence-Calibrated Goal-Conditioned RL.

This package implements the research direction described in the accompanying
QRC planning document: future states are treated as lower-bound evidence, random
cross-trajectory goals as weak negatives, and replay evidence is separated from
current-policy reachability.
"""

from .agent import ECGCRLAgent
from .config import ExperimentConfig, load_config

__all__ = ["ECGCRLAgent", "ExperimentConfig", "load_config"]
