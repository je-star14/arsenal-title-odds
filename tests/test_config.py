import tomllib

import config


def test_config_file_loads_with_every_section():
    with open(config.ROOT / "config.toml", "rb") as f:
        cfg = tomllib.load(f)
    assert {"forecast", "settings", "simulation", "paths"} <= cfg.keys()
    assert {"published", "tuned"} <= cfg["settings"].keys()
    for s in cfg["settings"].values():
        assert {"decay", "xg_weight", "ridge"} <= s.keys()


def test_settings_are_in_sensible_ranges():
    for decay, xg_weight, ridge in (config.PUBLISHED, config.TUNED):
        assert decay >= 0
        assert 0 <= xg_weight <= 1
        assert ridge > 0
    assert config.N_SIMS > 0
    assert isinstance(config.SEED, int)


def test_published_settings_match_the_readme():
    # README: decay 0.002, 50/50 goals and xG, ridge 2.0, 50,000 simulated seasons.
    assert config.PUBLISHED == (0.002, 0.5, 2.0)
    assert config.N_SIMS == 50_000


def test_forecast_date_and_paths():
    import pandas as pd
    assert pd.Timestamp(config.FORECAST_DATE) == pd.Timestamp("2026-12-15")
    assert config.CURRENT_SEASON == "2026-27"
    assert config.RAW == config.ROOT / "data" / "raw"
    assert config.OUT == config.ROOT / "outputs"
