"""neatload: messy vendor CSV -> clean Parquet + CREATE TABLE.

Library use:

    from neatload import NeatloadConfig, to_parquet
    result = to_parquet(NeatloadConfig(input_path=Path("orders_raw.csv")))
"""

from neatload.cli import main
from neatload.models import NeatloadConfig, RunReport
from neatload.pipeline import RunResult, to_parquet, version

__version__ = version()
__all__ = [
    "NeatloadConfig",
    "RunReport",
    "RunResult",
    "__version__",
    "main",
    "to_parquet",
]
