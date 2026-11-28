"""
File: tests/test_mapping.py

Unit tests for the CARL-style mapping on Taxi-v3.

What we test:
1) Range checks / invariants:
   - l in {0,1,2}, wp in {0,1}, nw in {0..14}
2) Correctness of nw encoding:
   - For each direction (S,N,E,W):
       if moving in that direction keeps taxi position unchanged -> the corresponding bit must be set
       else -> bit must NOT be set
3) Spot checks for wp and l using known encoded states (via env.unwrapped.encode).
"""

import pytest

# Try gymnasium first (your project uses it). Fallback to gym if needed.
try:
    import gymnasium as gym
except ImportError:  # pragma: no cover
    import gym  # type: ignore

# Adjust this import to your actual module location.
# If you placed mapping.py at src/CPRL/causal/mapping.py and run tests from project root,
# then it should work as-is if 'src' is on PYTHONPATH. Otherwise see notes below.
from CPRL.causal.mapping import phi, compute_nearest_wall, NW_WEIGHTS, DIR_ACTIONS


def _extract_wall_bits(nw_value: int) -> dict:
    """
    Convert the decimal nw value back into boolean flags for each direction.
    """
    return {d: 1 if (nw_value & w) != 0 else 0 for d, w in NW_WEIGHTS.items()}


@pytest.fixture(scope="module")
def env():
    """
    Create a single Taxi-v3 environment for all tests.
    We only need it for decode/encode and the transition table P.
    """
    e = gym.make("Taxi-v3")
    e.reset(seed=0)
    return e


def test_phi_value_ranges(env):
    """
    Basic sanity: phi outputs should be in the expected domains.
    We test multiple random states by iterating through a subset.
    """
    # Taxi-v3 has 500 states (0..499)
    for s in range(0, 500, 7):  # sample every 7th state
        x = phi(env, s)
        assert x.l in (0, 1, 2), f"Unexpected l={x.l} for state={s}"
        assert x.wp in (0, 1), f"Unexpected wp={x.wp} for state={s}"
        assert 0 <= x.nw <= 14, f"Unexpected nw={x.nw} for state={s}"
        assert x.nw != 15, "nw=15 (1111) should not occur according to CARL definition"


def test_nw_matches_blocked_moves(env):
    """
    Strong correctness test for nw:
    For each direction d in {S,N,E,W}, compute whether the movement is blocked
    (i.e., taxi position does not change), and verify that nw sets the corresponding bit.
    """
    for s in range(0, 500, 5):  # sample a decent amount of states
        nw_value = compute_nearest_wall(env, s)
        bits = _extract_wall_bits(nw_value)

        r, c, _, _ = env.unwrapped.decode(s)

        for d, a in DIR_ACTIONS.items():
            # Taxi-v3 transition table: P[state][action] = [(prob, next_state, reward, done)]
            next_state = env.unwrapped.P[s][a][0][1]
            nr, nc, _, _ = env.unwrapped.decode(next_state)

            blocked = 1 if (nr, nc) == (r, c) else 0
            assert bits[d] == blocked, (
                f"nw mismatch for state={s} dir={d}: "
                f"expected blocked={blocked} but nw_bits[{d}]={bits[d]} "
                f"(nw={nw_value})"
            )


def test_wp_encoding(env):
    """
    Spot-check wp:
    In Taxi-v3, passenger_loc == 4 means passenger is in taxi -> wp must be 1.
    Otherwise wp must be 0.
    """
    # Choose any taxi row/col and destination; passenger_loc=4 means 'in taxi'
    s_in_taxi = env.unwrapped.encode(2, 2, 4, 0)
    x = phi(env, s_in_taxi)
    assert x.wp == 1, "wp should be 1 when passenger_loc==4"

    # Passenger waiting at one of the 4 locations (0..3)
    s_waiting = env.unwrapped.encode(2, 2, 1, 0)
    x2 = phi(env, s_waiting)
    assert x2.wp == 0, "wp should be 0 when passenger_loc!=4"


def test_l_encoding_at_destination(env):
    """
    Spot-check l=2 (at destination):
    If taxi position equals destination coordinates, l must be 2.
    """
    # Destination index 0 corresponds to env.unwrapped.locs[0]
    dest_r, dest_c = env.unwrapped.locs[0]
    s = env.unwrapped.encode(dest_r, dest_c, 4, 0)  # passenger can be in taxi; should still be l=2
    x = phi(env, s)
    assert x.l == 2, f"Expected l=2 at destination, got l={x.l}"


def test_l_encoding_at_pickup_when_passenger_waiting(env):
    """
    Spot-check l=1 (at pickup location, passenger not in taxi):
    If passenger is waiting at loc k (0..3) and taxi is at that loc, l should be 1
    unless it is also destination (then l=2 takes precedence).
    """
    # pick passenger location 1
    pr, pc = env.unwrapped.locs[1]
    # destination choose 0 so it's very unlikely to coincide with loc 1; if it does, test is still correct
    s = env.unwrapped.encode(pr, pc, 1, 0)  # passenger waiting at loc=1
    x = phi(env, s)

    # If pickup coincides with destination (rare), l=2 should override.
    if (pr, pc) == tuple(env.unwrapped.locs[0]):
        assert x.l == 2
    else:
        assert x.l == 1, f"Expected l=1 at pickup (passenger waiting), got l={x.l}"
