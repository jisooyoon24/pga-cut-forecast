"""Serve the cut probability for a completed PGA opening-round scorecard."""

import logging
from typing import Self
from uuid import uuid4

import pandas as pd
from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field, model_validator

from dsm_project.artifacts import ModelBundle
from dsm_project.data.round_one import HOLES_PER_ROUND, ROUND_ONE_PROFILE_COLUMNS

LOGGER = logging.getLogger("dsm_project.service")
PGA_CUT_TASK = "pga_cut_probability"


class RoundOneScorecard(BaseModel):
    """Three Round 1 measurements used by the cut model."""

    model_config = ConfigDict(extra="forbid", strict=True)

    round1_to_par: int = Field(ge=-72, le=72, description="Strokes relative to par")
    birdies: int = Field(ge=0, le=HOLES_PER_ROUND, description="Holes one under par")
    bogeys_or_worse: int = Field(
        ge=0, le=HOLES_PER_ROUND, description="Holes at least one over par"
    )

    @model_validator(mode="after")
    def validate_hole_counts(self) -> Self:
        """Reject counts that cannot fit in a single 18-hole round."""
        if self.birdies + self.bogeys_or_worse > HOLES_PER_ROUND:
            raise ValueError(
                f"Birdies and bogeys or worse must total {HOLES_PER_ROUND} or fewer."
            )
        return self


class CutProbability(BaseModel):
    """An estimated probability tied to the loaded artifact and request."""

    request_id: str
    model_name: str
    model_version: str
    make_cut_probability: float = Field(ge=0.0, le=1.0)


def cut_prediction_router(bundle: ModelBundle) -> APIRouter:
    """Build the inference route using the artifact's feature and class order."""
    features = bundle.metadata["feature_names"]
    if len(features) != len(ROUND_ONE_PROFILE_COLUMNS) or set(features) != set(
        ROUND_ONE_PROFILE_COLUMNS
    ):
        raise ValueError("The PGA cut artifact must define the three Round 1 features.")
    labels = list(bundle.estimator.classes_)
    if len(labels) != 2 or bundle.metadata["positive_label"] not in labels:
        raise ValueError("The PGA cut artifact must define a positive binary label.")
    positive_index = labels.index(bundle.metadata["positive_label"])
    model_name = bundle.metadata["model_name"]
    model_version = bundle.metadata["model_version"]
    router = APIRouter()

    @router.post("/predict", response_model=CutProbability)
    def predict(scorecard: RoundOneScorecard) -> CutProbability:
        frame = pd.DataFrame([scorecard.model_dump()], columns=features)
        probability = bundle.estimator.predict_proba(frame)[0, positive_index]
        request_id = str(uuid4())
        LOGGER.info(
            "PGA cut probability estimated",
            extra={"request_id": request_id, "model_version": model_version},
        )
        return CutProbability(
            request_id=request_id,
            model_name=model_name,
            model_version=model_version,
            make_cut_probability=float(probability),
        )

    return router
