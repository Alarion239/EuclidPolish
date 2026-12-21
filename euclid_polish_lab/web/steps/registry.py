"""Every step the console can submit."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from euclid_polish_lab.web.steps.base import FASRCPipelineStep
from euclid_polish_lab.web.steps.euclid import (
    ArchiveFieldSampleStep,
    EuclidCutoutDownloadStep,
    EuclidPSFExtractStep,
    EuclidQueryStep,
    EuclidVerifyPhotometryStep,
    PSFRotationPoolStep,
    VISNoiseSampleStep,
)
from euclid_polish_lab.web.steps.generation import SyntheticGenerateStep
from euclid_polish_lab.web.steps.poster import PosterCutoutStep
from euclid_polish_lab.web.steps.tng import (
    MeasureTngRadiiStep,
    TngGridStep,
    TngSkirtAtlasDownloadStep,
    TngStackStep,
)
from euclid_polish_lab.web.steps.training import EnsembleTrainStep

STEP_CLASSES: tuple[Callable[[], FASRCPipelineStep], ...] = (
    VISNoiseSampleStep,
    ArchiveFieldSampleStep,
    EuclidQueryStep,
    EuclidVerifyPhotometryStep,
    EuclidCutoutDownloadStep,
    EuclidPSFExtractStep,
    PSFRotationPoolStep,
    TngSkirtAtlasDownloadStep,
    MeasureTngRadiiStep,
    TngGridStep,
    TngStackStep,
    PosterCutoutStep,
    SyntheticGenerateStep,
    EnsembleTrainStep,
)


@dataclass(frozen=True)
class StepRegistry:
    """Lookup helper: ``REGISTRY.get("ensemble_train")`` → step instance."""

    by_id: dict[str, FASRCPipelineStep] = field(default_factory=dict)

    @classmethod
    def build(cls) -> StepRegistry:
        return cls(by_id={k.__name__ and step.step_id: step
                          for k in STEP_CLASSES
                          for step in [k()]})

    def get(self, step_id: str) -> FASRCPipelineStep:
        s = self.by_id.get(step_id)
        if s is None:
            raise KeyError(f"unknown pipeline step: {step_id!r}")
        return s

    def all(self) -> list[FASRCPipelineStep]:
        return list(self.by_id.values())


REGISTRY = StepRegistry.build()
