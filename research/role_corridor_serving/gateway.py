"""Named gateway endpoint. Reuse the two pinned CPU modules across play calls."""
from functools import lru_cache

try:
    from .predictor import RoleCorridorPredictor, pl
except ImportError:  # Direct script imports from the study directory.
    from predictor import RoleCorridorPredictor, pl


@lru_cache(maxsize=1)
def _predictor():
    return RoleCorridorPredictor()


def predict(test, test_input):
    result = _predictor().predict(test, test_input)
    return pl.from_pandas(result) if isinstance(test, pl.DataFrame) else result
