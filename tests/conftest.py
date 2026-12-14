import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nifty_strategy.config import Config  # noqa: E402
from nifty_strategy.features import build_features  # noqa: E402
from nifty_strategy.labels import make_labels  # noqa: E402
from nifty_strategy.model import build_dataset  # noqa: E402
from nifty_strategy.synthetic import synthetic_prices  # noqa: E402

# Small and single-process so the tests are quick and exactly repeatable. The
# synthetic tickers were never index members, so every row is traded.
FAST = Config(n_estimators=20, n_jobs=1, workers=1, population=4, generations=1,
              point_in_time=False)


def dataset_from(prices: pd.DataFrame) -> pd.DataFrame:
    features, _ = build_features(prices)
    return build_dataset(features, make_labels(prices))


@pytest.fixture(scope="session")
def prices() -> pd.DataFrame:
    return synthetic_prices(n_tickers=3, n_days=900, seed=1)


@pytest.fixture(scope="session")
def dataset(prices) -> pd.DataFrame:
    return dataset_from(prices)
