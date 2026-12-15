"""
Pydantic request/response schemas for ToxGuard Multi-Label Content Flagger.
"""

from pydantic import BaseModel, Field, field_validator, model_validator
from typing import Annotated, Literal, Optional, Dict, List


ModelChoice = Literal["multilabel", "two_stage", "transformer", "both"]
ThresholdPreset = Literal["lenient", "moderate", "balanced", "cautious", "aggressive"]
LimitedText = Annotated[str, Field(min_length=1, max_length=4000)]
MAX_BATCH_CHARACTERS = 20_000


# Threshold presets based on optimal validation F1 scores
# Format: (toxicity, obscene, sexual_explicit, identity_attack, insult, threat)
# Stage 1 Toxicity Threshold must be passed before Stage 2 evaluates.

MULTILABEL_PRESETS = {
    "lenient":    {"toxicity": 0.65, "obscene": 0.50, "sexual_explicit": 0.45, "identity_attack": 0.55, "insult": 0.60, "threat": 0.45},
    "moderate":   {"toxicity": 0.60, "obscene": 0.45, "sexual_explicit": 0.40, "identity_attack": 0.50, "insult": 0.55, "threat": 0.40},
    "balanced":   {"toxicity": 0.55, "obscene": 0.40, "sexual_explicit": 0.35, "identity_attack": 0.45, "insult": 0.50, "threat": 0.35},
    "cautious":   {"toxicity": 0.50, "obscene": 0.35, "sexual_explicit": 0.30, "identity_attack": 0.40, "insult": 0.45, "threat": 0.30},
    "aggressive": {"toxicity": 0.45, "obscene": 0.30, "sexual_explicit": 0.25, "identity_attack": 0.35, "insult": 0.40, "threat": 0.25},
}

TWO_STAGE_PRESETS = {
    "lenient":    {"toxicity": 0.65, "obscene": 0.50, "sexual_explicit": 0.45, "identity_attack": 0.55, "insult": 0.60, "threat": 0.40},
    "moderate":   {"toxicity": 0.60, "obscene": 0.45, "sexual_explicit": 0.40, "identity_attack": 0.50, "insult": 0.55, "threat": 0.35},
    "balanced":   {"toxicity": 0.55, "obscene": 0.40, "sexual_explicit": 0.35, "identity_attack": 0.45, "insult": 0.50, "threat": 0.30},
    "cautious":   {"toxicity": 0.50, "obscene": 0.35, "sexual_explicit": 0.30, "identity_attack": 0.40, "insult": 0.45, "threat": 0.25},
    "aggressive": {"toxicity": 0.45, "obscene": 0.30, "sexual_explicit": 0.25, "identity_attack": 0.35, "insult": 0.40, "threat": 0.20},
}

class PredictRequest(BaseModel):
    text: LimitedText = Field(..., description="Text to analyze (up to 4,000 characters)")
    model_choice: ModelChoice = Field(
        "both", 
        description="Model to use: 'multilabel', 'two_stage', 'transformer', or 'both' "
                     "('both' = multilabel OR two_stage; transformer is a separate, optional third model)"
    )
    threshold_preset: ThresholdPreset = Field(
        "balanced",
        description="Threshold preset: 'lenient', 'moderate', 'balanced', 'cautious', 'aggressive'"
    )
    explain: bool = Field(
        False,
        description="If true and model_choice='transformer', also return word-level "
                     "attention-rollout importance scores in the 'explanation' field."
    )

    @field_validator("text")
    @classmethod
    def reject_blank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Text must not be blank")
        return value

class BatchPredictRequest(BaseModel):
    texts: list[LimitedText] = Field(..., min_length=1, max_length=50,
                                    description="1 to 50 comments, each up to 4,000 characters")
    model_choice: ModelChoice = Field("both")
    threshold_preset: ThresholdPreset = Field("balanced")

    @model_validator(mode="after")
    def check_texts(self):
        if any(not text.strip() for text in self.texts):
            raise ValueError("Batch comments must not be blank")
        if sum(len(text) for text in self.texts) > MAX_BATCH_CHARACTERS:
            raise ValueError(f"Batch may contain at most {MAX_BATCH_CHARACTERS:,} characters")
        return self

class WordImportance(BaseModel):
    token: str
    weight: float = Field(..., description="Normalized [0,1] attention-rollout importance score")


class PredictionResult(BaseModel):
    is_toxic: bool = Field(..., description="Overall toxicity flag")
    probabilities: Dict[str, float] = Field(..., description="Raw probabilities for each class")
    flags: Dict[str, bool] = Field(..., description="Boolean flags for each class based on thresholds")
    confidence: str = Field(..., description="HIGH, MEDIUM, or LOW based on margin from threshold")
    model_used: str = Field(..., description="The model used for this prediction")
    thresholds_applied: Dict[str, float] = Field(..., description="The thresholds used for evaluation")
    
    # If using 'both' mode, this field holds the individual model results for detailed comparison
    detailed_results: Optional[Dict[str, 'PredictionResult']] = None

    # Populated only for model_choice='transformer': word-level attention-rollout
    # importance scores explaining which words drove the prediction.
    explanation: Optional[List[WordImportance]] = None

class BatchPredictResponse(BaseModel):
    predictions: list[PredictionResult]

class HealthResponse(BaseModel):
    status: str
    models_loaded: bool
    models_count: int

class RandomCommentResponse(BaseModel):
    comment: dict
