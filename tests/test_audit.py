"""Team and coach roll-ups that produce the ledger, checked on a small synthetic season."""

import numpy as np
import pandas as pd
import pytest

from fourthdown.audit import rollup


@pytest.fixture
def season():
    """Two teams, two games each, four fourth downs per team."""
    audit = pd.DataFrame({
        "posteam": ["AAA"] * 4 + ["BBB"] * 4,
        "coach": ["Coach A"] * 4 + ["Coach B"] * 4,
        "game_id": ["g1", "g1", "g2", "g2", "g3", "g3", "g4", "g4"],
        "call": ["punt", "go", "fg", "punt", "go", "go", "punt", "go"],
        "recommended": ["go", "go", "go", "punt", "go", "punt", "punt", "go"],
        "wp_lost": [0.05, 0.0, 0.02, 0.0, 0.0, 0.01, 0.0, 0.0],
        "late": [False, False, True, False, False, False, False, True],
        "went": [0, 1, 0, 0, 1, 1, 0, 1],
        "go_over_expected": [-0.6, 0.4, -0.5, -0.1, 0.5, 0.7, -0.2, 0.3],
        "agreement": [0.95, 0.99, 0.80, 1.0, 0.97, 0.6, 1.0, 0.92],
        "margin": [0.03, 0.02, 0.004, 0.05, 0.02, 0.001, 0.04, 0.015],
    })
    rng = np.random.default_rng(0)
    lost_b = np.clip(audit["wp_lost"].to_numpy() + rng.normal(0, 0.005, (200, len(audit))), 0, None)
    return audit, lost_b


def test_rollup_totals(season):
    audit, lost_b = season
    t = rollup(audit, lost_b, "posteam").set_index("posteam")
    a = t.loc["AAA"]
    assert a["wp_lost"] == pytest.approx(0.07)
    assert a["wp_lost_excl_late"] == pytest.approx(0.05)
    assert a["lost_kicking"] + a["lost_going"] == pytest.approx(a["wp_lost"])
    assert a["games"] == 2 and a["fourth_downs"] == 4 and a["disagreements"] == 2
    assert a["go_rate"] == pytest.approx(0.25)
    assert a["aggressiveness"] == pytest.approx(100 * np.mean([-0.6, 0.4, -0.5, -0.1]))
    assert t.loc["BBB", "lost_going"] == pytest.approx(0.01)


def test_rollup_interval_sums_replicates_across_plays(season):
    audit, lost_b = season
    t = rollup(audit, lost_b, "posteam").set_index("posteam")
    tot = lost_b[:, :4].sum(axis=1)
    assert t.loc["AAA", "wp_lost_lo"] == pytest.approx(np.percentile(tot, 2.5))
    assert t.loc["AAA", "wp_lost_hi"] == pytest.approx(np.percentile(tot, 97.5))


def test_rollup_clear_go_spots_and_order(season):
    audit, lost_b = season
    t = rollup(audit, lost_b, "posteam")
    assert list(t["posteam"]) == ["AAA", "BBB"]      # most WP lost first
    a = t.set_index("posteam").loc["AAA"]
    # clear go = recommended go, 90%+ agreement, margin of at least 1 point: plays 1 and 2
    assert a["clear_go_spots"] == 2 and a["clear_go_followed"] == pytest.approx(0.5)


def test_rollup_by_coach_matches_by_team(season):
    audit, lost_b = season
    teams = rollup(audit, lost_b, "posteam").set_index("team")
    coaches = rollup(audit, lost_b, "coach").set_index("team")
    assert coaches.loc["AAA", "coach"] == "Coach A"
    assert coaches.loc["AAA", "wp_lost"] == pytest.approx(teams.loc["AAA", "wp_lost"])
