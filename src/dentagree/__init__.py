"""dentagree: observer-agreement analysis for dental imaging studies.

Research and education use only; not a medical device.
"""

__version__ = "1.0.0"

from .coefficients import (  # noqa: E402
    cohen_kappa,
    fleiss_kappa,
    gwet_ac,
    gwet_ac_pair,
    krippendorff_alpha,
    pabak,
    percent_agreement,
    weight_matrix,
)
from .continuous import bland_altman, icc  # noqa: E402
from .study import ParameterSpec, Study, holm  # noqa: E402

__all__ = [
    "__version__",
    "cohen_kappa",
    "fleiss_kappa",
    "gwet_ac",
    "gwet_ac_pair",
    "krippendorff_alpha",
    "pabak",
    "percent_agreement",
    "weight_matrix",
    "icc",
    "bland_altman",
    "Study",
    "ParameterSpec",
    "holm",
]
