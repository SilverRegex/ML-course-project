"""Official one-play serving callback. Weights load lazily once per process."""
from functools import lru_cache
import polars as pl
from .predictor import RoleEnergyPredictor


@lru_cache(maxsize=1)
def _predictor():
    return RoleEnergyPredictor()


def predict(test, test_input):
    frame = _predictor().predict(test, test_input)
    return pl.from_pandas(frame) if isinstance(test, pl.DataFrame) else frame
