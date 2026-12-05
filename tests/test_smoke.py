from src.main import main


def test_main_runs(tmp_path, capsys):
    main(out_dir=str(tmp_path), n_train=300, n_test=50)
    assert "hybrid" in capsys.readouterr().out
    assert (tmp_path / "train_calls.jsonl").exists()
