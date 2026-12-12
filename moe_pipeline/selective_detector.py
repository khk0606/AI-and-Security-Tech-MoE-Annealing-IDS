"""Inference for a binary detector with a deferral region."""
from dataclasses import dataclass

import numpy as np


@dataclass
class SelectiveDetector:
    basic: object
    detail: object
    low: float
    high: float
    detailed_threshold: float

    def predict_with_route(self, frame):
        score = self.basic.predict_proba(frame)[:, 1]
        routed = (score >= self.low) & (score < self.high)
        predictions = score >= self.high
        if routed.any():
            columns = frame.columns.get_indexer(self.detail.features)
            if (columns < 0).any():
                raise ValueError("Deferred flows require all detailed detector columns")
            inputs = frame.iloc[np.flatnonzero(routed), columns]
            predictions[routed] = self.detail.predict_proba(inputs)[:, 1] >= self.detailed_threshold
        return predictions, routed

    def predict(self, frame):
        return self.predict_with_route(frame)[0]
