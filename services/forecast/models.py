"""Canonical forecast model names.

The runner maps these names to model classes. They are defined here, rather
than next to that mapping, so a caller can resolve a spelling without importing
the runner, which loads TensorFlow.
"""

from __future__ import annotations

# Mixed case is deliberate: "BiLSTM" and "CNN-LSTM" are the names the runner
# stores a model under, and a case-insensitive lookup must resolve to these.
MODEL_NAMES: tuple[str, ...] = ("LSTM", "BiLSTM", "GRU", "CNN-LSTM")

_MODEL_NAMES = {name.casefold(): name for name in MODEL_NAMES}


def canonical_model_name(model: str) -> str | None:
    """Resolve a model spelling to a canonical name, or None when it is unknown.

    Matching is case-insensitive and ignores surrounding whitespace, so
    "bilstm" and "cnn-lstm" become "BiLSTM" and "CNN-LSTM". An unknown
    spelling is not guessed.

    Args:
        model: The model name the caller asked for.

    Returns:
        The canonical name, or None when no name matches.
    """
    if not isinstance(model, str):
        return None
    return _MODEL_NAMES.get(model.strip().casefold())
