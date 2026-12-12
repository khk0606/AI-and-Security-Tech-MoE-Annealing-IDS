"""Data identity shared by ranking and search; no row contents are exported."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd


def dataset_fingerprint(X: pd.DataFrame, y: np.ndarray) -> str:
    y = np.asarray(y)
    if y.ndim != 1 or len(y) != len(X) or not np.isin(y, [0, 1]).all():
        raise ValueError("Fingerprint requires one normalized binary label per row.")
    schema = {
        "version": 1, "columns": list(X.columns),
        "dtypes": [str(t) for t in X.dtypes], "rows": len(X),
    }
    digest = hashlib.sha256()
    digest.update(json.dumps(schema, ensure_ascii=False, sort_keys=True).encode("utf-8"))
    hashes = pd.util.hash_pandas_object(X, index=False).to_numpy(dtype="<u8")
    digest.update(hashes.tobytes())
    digest.update(y.astype(np.int8).tobytes())
    return digest.hexdigest()
