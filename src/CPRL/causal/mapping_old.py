"""
File: src/CPRL/causal/mapping.py

This module implements the CARL-style mapping function phi for the Taxi-v3 environment.

CARL maps the Taxi state factors (tr, tc, pl, pd) to a relational representation X = (l, wp, nw),
where:
- l  ∈ {0,1,2}  : relational location category
- wp ∈ {0,1}    : "with passenger" (passenger in taxi)
- nw ∈ {0..14}  : nearest wall encoding (a 4-bit vector over directions mapped to a decimal number)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import gymnasium as gym


# Taxi-v3 action meanings (Gymnasium Taxi):
# 0: South, 1: North, 2: East, 3: West, 4: Pickup, 5: Dropoff
DIR_ACTIONS = {
    "S": 0,
    "N": 1,
    "E": 2,
    "W": 3,
}

# Weights for converting the 4-bit "nearest wall" vector to a decimal number.
# IMPORTANT:
# The CARL paper gives an example where "only North wall" corresponds to decimal 4.
# To satisfy that example, we assign weight 4 to 'N'.
NW_WEIGHTS = {
    "S": 1,
    "E": 2,
    "N": 4,
    "W": 8,
}


@dataclass(frozen=True)
class RelationalState:
    """
    Container for the relational state representation.

    Attributes
    ----------
    l : int
        Location category:
        0 = on road (none of the special locations),
        1 = at passenger pickup location (and passenger not yet in taxi),
        2 = at passenger destination location.
    wp : int
        With passenger:
        0 = passenger not in taxi,
        1 = passenger in taxi.
    nw : int
        Nearest wall encoding: decimal value of a 4-bit vector indicating whether a wall
        blocks movement in each direction (S, N, E, W). Values range from 0..14 (15 is excluded
        in the CARL paper's definition).
    """
    l: int
    wp: int
    nw: int


def _get_deterministic_next_state(env: gym.Env, state: int, action: int) -> int:
    """
    Taxi-v3 uses a transition table env.unwrapped.P[state][action] which stores a list of
    (probability, next_state, reward, done) tuples.

    In Taxi-v3 transitions are deterministic, so we can take the first tuple.
    """
    transitions = env.unwrapped.P[state][action]
    # transitions is a list like [(1.0, next_state, reward, done)]
    return transitions[0][1]


def compute_with_passenger(pass_loc: int) -> int:
    """
    In Taxi-v3, passenger location is encoded as:
    0..3 = passenger at one of the 4 fixed pickup locations
    4    = passenger is in the taxi

    Returns
    -------
    int
        1 if passenger is in taxi, else 0.
    """
    return 1 if pass_loc == 4 else 0


def compute_location_category(
    taxi_row: int,
    taxi_col: int,
    pass_loc: int,
    dest_idx: int,
    locs: Tuple[Tuple[int, int], ...],
) -> int:
    """
    Compute 'l' ∈ {0,1,2} based on taxi position relative to passenger pickup and destination.

    Rules:
    - l = 2 if taxi is at the destination location (regardless of passenger status).
    - l = 1 if passenger is NOT in taxi and taxi is at the passenger pickup location.
    - else l = 0.
    """
    dest_r, dest_c = locs[dest_idx]
    if (taxi_row, taxi_col) == (dest_r, dest_c):
        return 2

    # Only meaningful if passenger is still waiting at a pickup location (0..3).
    if pass_loc in (0, 1, 2, 3):
        pass_r, pass_c = locs[pass_loc]
        if (taxi_row, taxi_col) == (pass_r, pass_c):
            return 1

    return 0


def compute_nearest_wall(env: gym.Env, state: int) -> int:
    """
    Compute 'nw' as a decimal encoding of a 4-bit vector indicating whether there is a wall
    blocking movement in each direction (S, N, E, W).

    We detect a wall by checking if taking the move action leaves the taxi position unchanged.
    This uses the environment's transition table, so it is robust and does not require us
    to hardcode the map.

    Returns
    -------
    int
        Decimal value (0..14). Note: value 15 (all directions blocked) should not occur
        in standard Taxi-v3 maps.
    """
    taxi_row, taxi_col, pass_loc, dest_idx = env.unwrapped.decode(state)

    nw_value = 0
    for d, a in DIR_ACTIONS.items():
        next_state = _get_deterministic_next_state(env, state, a)
        nr, nc, _, _ = env.unwrapped.decode(next_state)

        blocked = 1 if (nr, nc) == (taxi_row, taxi_col) else 0
        if blocked:
            nw_value += NW_WEIGHTS[d]

    return nw_value


def phi(env: gym.Env, state: int) -> RelationalState:
    """
    CARL-style mapping phi: Taxi-v3 integer state -> RelationalState(l, wp, nw)

    Parameters
    ----------
    env : gym.Env
        A Gymnasium Taxi-v3 environment instance (created by gym.make("Taxi-v3")).
    state : int
        Integer-encoded Taxi-v3 state.

    Returns
    -------
    RelationalState
        (l, wp, nw) representation.
    """
    taxi_row, taxi_col, pass_loc, dest_idx = env.unwrapped.decode(state)

    # Fixed pickup/destination coordinates in Taxi-v3 are available as env.unwrapped.locs
    locs = tuple(tuple(x) for x in env.unwrapped.locs)

    wp = compute_with_passenger(pass_loc)
    l = compute_location_category(taxi_row, taxi_col, pass_loc, dest_idx, locs)
    nw = compute_nearest_wall(env, state)

    return RelationalState(l=l, wp=wp, nw=nw)


def phi_transition(env: gym.Env, state: int, next_state: int) -> Dict[str, int]:
    """
    Convenience function to compute relational features for both current and next state.

    Returns a flat dict that is easy to turn into a DataFrame row.
    """
    cur = phi(env, state)
    nxt = phi(env, next_state)

    return {
        "l_t": cur.l,
        "wp_t": cur.wp,
        "nw_t": cur.nw,
        "l_t1": nxt.l,
        "wp_t1": nxt.wp,
        "nw_t1": nxt.nw,
    }
