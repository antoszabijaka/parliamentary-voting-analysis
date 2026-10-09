from run_experiments import run_experiment
import program


def test_run_experiment_monkeypatched(monkeypatch, tmp_path):
    # Replace heavy pipeline with a lightweight stub
    def fake_pipeline(args):
        return {'silhouette': 0.42}

    monkeypatch.setattr(program, 'run_pipeline', fake_pipeline)

    params = {'method': 'hierarchical', 'pca': 30, 'n_clusters': 5}
    res = run_experiment(params)

    assert 'timestamp' in res
    assert 'silhouette_score' in res
    assert abs(res['silhouette_score'] - 0.42) < 1e-9
