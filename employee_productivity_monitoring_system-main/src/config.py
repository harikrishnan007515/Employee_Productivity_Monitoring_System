"""
Configuration module for Employee Productivity Monitoring System.
Centralized settings for YOLO, HAR, ROI, and state detection parameters.
"""

from dataclasses import dataclass
from typing import Set, Dict, Tuple


@dataclass
class ModelConfig:
    """YOLO and HAR model settings."""
    yolo_weights: str = "../models/yolo11m-pose.pt"
    har_model_name: str = "../models/HAR"
    device: str = "cuda"  # or 'cpu'
    conf_threshold: float = 0.5
    iou_threshold: float = 0.45


@dataclass
class StateDetectionConfig:
    """Parameters for state classification logic."""
    absent_timeout_sec: float = 30.0
    motion_threshold: float = 0.03
    state_smooth_window: int = 12


@dataclass
class ActionLabelConfig:
    """Action label mappings."""
    working_labels: Set[str] = None
    idle_labels: Set[str] = None

    def __post_init__(self) -> None:
        if self.working_labels is None:
            self.working_labels = {
                "clapping",
                "using_laptop",
                "calling",
                "texting",
                "hugging",
                "running",
            }
        if self.idle_labels is None:
            self.idle_labels = {
                "sitting",
                "sleeping",
                "laughing",
                "listening_to_music",
                "drinking",
                "eating",
            }


@dataclass
class UIConfig:
    """Visual annotation settings."""
    state_colors: Dict[str, Tuple[int, int, int]] = None

    def __post_init__(self) -> None:
        if self.state_colors is None:
            self.state_colors = {
                "WORKING": (0, 220, 0),      # Green
                "IDLE": (0, 165, 255),       # Orange
                "ABSENT": (0, 0, 255),       # Red
            }


@dataclass
class ProjectConfig:
    """Top-level configuration."""
    model: ModelConfig = None
    state_detection: StateDetectionConfig = None
    action_labels: ActionLabelConfig = None
    ui: UIConfig = None

    def __post_init__(self) -> None:
        if self.model is None:
            self.model = ModelConfig()
        if self.state_detection is None:
            self.state_detection = StateDetectionConfig()
        if self.action_labels is None:
            self.action_labels = ActionLabelConfig()
        if self.ui is None:
            self.ui = UIConfig()


def get_default_config() -> ProjectConfig:
    """Return the default project configuration."""
    return ProjectConfig()
