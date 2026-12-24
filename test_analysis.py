from analysis import TEST_DAYS, effects, features, load, run


def test_lags_only_look_backwards():
    df = load()
    X = features(df)
    assert X["lag_2"].iloc[50] == df["cnt"].iloc[48]
    assert X["lag_7"].iloc[50] == df["cnt"].iloc[43]


def test_models_beat_the_baseline():
    results = run(load())
    baseline, *models = results["models"]
    assert len(results["actual"]) == TEST_DAYS
    assert min(m["mae"] for m in models) < baseline["mae"]


def test_effects_cover_every_day():
    df = load()
    for groups in effects(df).values():
        assert sum(g["n"] for g in groups) == len(df)
        assert abs(sum(g["n"] * g["mean"] for g in groups) / len(df) - df["cnt"].mean()) < 1
