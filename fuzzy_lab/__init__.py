"""fuzzy-lab: a zero-dependency fuzzy logic inference toolkit.

Membership functions, linguistic variables, Mamdani and Sugeno
inference with firing-strength reports, several defuzzifiers, built-in
example systems and JSON system definitions — standard library only.
"""

from .defuzz import (bisector, centroid, defuzzify, largest_of_maximum,
                     mean_of_maximum, smallest_of_maximum)
from .inference import (Condition, LinearConsequent, MamdaniResult,
                        MamdaniRule, MamdaniSystem, RuleFiring, SugenoResult,
                        SugenoRule, SugenoSystem)
from .membership import (Gaussian, GeneralizedBell, MembershipFunction,
                         Sigmoid, Trapezoidal, Triangular, gaussian, gbell,
                         membership_from_dict, sigmoid, trapezoidal,
                         triangular)
from .plot import ascii_plot
from .systems import (BUILTIN_SYSTEMS, fan_system, get_builtin_system,
                      load_system, sugeno_tip_system, system_from_dict,
                      system_to_dict, tip_system)
from .variables import FuzzyVariable

__version__ = "0.1.0"

__all__ = [
    "BUILTIN_SYSTEMS",
    "Condition",
    "FuzzyVariable",
    "Gaussian",
    "GeneralizedBell",
    "LinearConsequent",
    "MamdaniResult",
    "MamdaniRule",
    "MamdaniSystem",
    "MembershipFunction",
    "RuleFiring",
    "Sigmoid",
    "SugenoResult",
    "SugenoRule",
    "SugenoSystem",
    "Trapezoidal",
    "Triangular",
    "__version__",
    "ascii_plot",
    "bisector",
    "centroid",
    "defuzzify",
    "fan_system",
    "gaussian",
    "gbell",
    "get_builtin_system",
    "largest_of_maximum",
    "load_system",
    "mean_of_maximum",
    "membership_from_dict",
    "sigmoid",
    "smallest_of_maximum",
    "sugeno_tip_system",
    "system_from_dict",
    "system_to_dict",
    "tip_system",
    "trapezoidal",
    "triangular",
]
