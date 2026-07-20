from typing import List
from pydantic import BaseModel, Field


class TransactionRequest(BaseModel):
    """
    Financial transaction payload for real-time fraud prediction.
    """
    Time: float = Field(..., description="Transaction elapsed seconds", example=86400.0)
    Amount: float = Field(..., description="Transaction amount in local currency", example=149.99)
    # PCA numerical feature inputs (V1..V28)
    V1: float = Field(0.0, description="PCA feature V1")
    V2: float = Field(0.0, description="PCA feature V2")
    V3: float = Field(0.0, description="PCA feature V3")
    V4: float = Field(0.0, description="PCA feature V4")
    V5: float = Field(0.0, description="PCA feature V5")
    V6: float = Field(0.0, description="PCA feature V6")
    V7: float = Field(0.0, description="PCA feature V7")
    V8: float = Field(0.0, description="PCA feature V8")
    V9: float = Field(0.0, description="PCA feature V9")
    V10: float = Field(0.0, description="PCA feature V10")
    V11: float = Field(0.0, description="PCA feature V11")
    V12: float = Field(0.0, description="PCA feature V12")
    V13: float = Field(0.0, description="PCA feature V13")
    V14: float = Field(0.0, description="PCA feature V14")
    V15: float = Field(0.0, description="PCA feature V15")
    V16: float = Field(0.0, description="PCA feature V16")
    V17: float = Field(0.0, description="PCA feature V17")
    V18: float = Field(0.0, description="PCA feature V18")
    V19: float = Field(0.0, description="PCA feature V19")
    V20: float = Field(0.0, description="PCA feature V20")
    V21: float = Field(0.0, description="PCA feature V21")
    V22: float = Field(0.0, description="PCA feature V22")
    V23: float = Field(0.0, description="PCA feature V23")
    V24: float = Field(0.0, description="PCA feature V24")
    V25: float = Field(0.0, description="PCA feature V25")
    V26: float = Field(0.0, description="PCA feature V26")
    V27: float = Field(0.0, description="PCA feature V27")
    V28: float = Field(0.0, description="PCA feature V28")


class PredictionResponse(BaseModel):
    """
    Model output response schema.
    """
    is_fraud: bool = Field(..., description="Predicted fraud binary flag")
    fraud_probability: float = Field(..., description="Model estimated fraud probability [0.0 - 1.0]")
    model_version: str = Field(..., description="Active production model version")
    status: str = Field("success", description="Response status message")


class BatchTransactionRequest(BaseModel):
    """
    Batch transaction payloads.
    """
    transactions: List[TransactionRequest] = Field(..., description="List of transaction payload objects")


class BatchPredictionResponse(BaseModel):
    """
    Batch inference response.
    """
    predictions: List[PredictionResponse]
    total_processed: int
