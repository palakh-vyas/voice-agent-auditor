from src.main import main


def test_main_runs(tmp_path, capsys):
    main(out_dir=str(tmp_path), n_train=50, n_test=20)
    assert "calls generated" in capsys.readouterr().out
    assert (tmp_path / "train_calls.jsonl").exists()
