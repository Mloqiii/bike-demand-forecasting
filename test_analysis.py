from analysis import TEST_DAYS, features, load, run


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
