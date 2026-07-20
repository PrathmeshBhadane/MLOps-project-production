"""
Feast Feature Store Definitions for Transaction Fraud Features.
Defines entity definitions, data sources, and feature views.
"""
from typing import Dict, Any


def get_feature_view_schema() -> Dict[str, Any]:
    """
    Returns feature view schema specifications for transaction entities.
    """
    return {
        "entity_key": "transaction_id",
        "features": ["log_amount", "hour_sin", "hour_cos"] + [f"V{i}" for i in range(1, 29)],
        "ttl_days": 30,
    }
