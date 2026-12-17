"""Shared oxidation-state candidates and charge-balance search."""

from __future__ import annotations

import itertools
from functools import lru_cache
from typing import Dict, Optional, Tuple


# Decimal formula inputs may carry a small rounding error. Keep this separate
# from stoichiometry / integer-atom tolerances used by the generation engine.
CHARGE_TOLERANCE = 1e-3

# Project-preferred states come before pymatgen's broader candidate list.
PREFERRED_OX = {
    "P": 5,
    "As": 5,
    "Sb": 5,
    "Si": 4,
    "Sn": 4,
    "Ge": 4,
    "Fe": 3,
    "W": 5,
    "H": 1,
}

AMBIGUOUS_OX = {
    "S": (-2, 6),
    "W": (5, 6, 4),
    "As": (5, 3),
    "Sb": (5, 3),
    "Sn": (4, 2),
    "Fe": (3, 2),
    "Cu": (1, 2),
}

NOBLE_GASES = {"He", "Ne", "Ar", "Kr", "Xe", "Rn"}


@lru_cache(maxsize=None)
def _common_oxidation_states(symbol: str) -> Tuple[int, ...]:
    """Return integer oxidation states known to pymatgen."""
    try:
        from pymatgen.core import Element

        element = Element(symbol)
        states = element.common_oxidation_states or element.oxidation_states
        values = [
            int(round(float(state)))
            for state in states
            if isinstance(state, (int, float))
            and abs(float(state) - round(float(state))) < 1e-9
        ]
        return tuple(dict.fromkeys(values))
    except Exception:
        return ()


def oxidation_candidates(symbol: str) -> Tuple[int, ...]:
    """Return project-preferred states followed by other common states."""
    preferred = []
    if symbol in PREFERRED_OX:
        preferred.append(PREFERRED_OX[symbol])
    preferred.extend(AMBIGUOUS_OX.get(symbol, ()))
    candidates = list(
        dict.fromkeys(preferred + list(_common_oxidation_states(symbol)))
    )
    if not candidates and symbol in NOBLE_GASES:
        candidates = [0]
    return tuple(candidates)


def composition_charge(
    counts: Dict[str, float], oxidation: Dict[str, int]
) -> float:
    """Calculate the net charge of a composition under one valence model."""
    return sum(
        oxidation.get(element, 0.0) * amount
        for element, amount in counts.items()
    )


def find_neutral_valence_model(
    *compositions: Dict[str, float],
) -> Optional[Dict[str, int]]:
    """Find one oxidation-state assignment that neutralizes every composition.

    The search is capped at 4096 combinations to bound planning cost.
    """
    elements = set()
    for counts in compositions:
        elements.update(counts)

    candidates = {
        element: oxidation_candidates(element) for element in elements
    }
    if any(not states for states in candidates.values()):
        return None

    oxidation = {element: states[0] for element, states in candidates.items()}
    if all(
        abs(composition_charge(counts, oxidation)) <= CHARGE_TOLERANCE
        for counts in compositions
    ):
        return oxidation

    variable = sorted(
        (element for element, states in candidates.items() if len(states) > 1),
        key=lambda element: (len(candidates[element]), element),
    )
    max_combinations = 4096
    chosen = []
    total = 1
    for element in variable:
        if total * len(candidates[element]) > max_combinations:
            break
        chosen.append(element)
        total *= len(candidates[element])

    for values in itertools.product(*(candidates[element] for element in chosen)):
        trial = dict(oxidation)
        trial.update(zip(chosen, values))
        if all(
            abs(composition_charge(counts, trial)) <= CHARGE_TOLERANCE
            for counts in compositions
        ):
            return trial
    return None
