from src.main import main


def test_main_runs(tmp_path, capsys):
    main(out_dir=str(tmp_path), n_train=300, n_test=50)
    out = capsys.readouterr().out
    assert "hybrid" in out and "INVARIANTS: PASS" in out and "INVARIANTS after restart: PASS" in out
    assert (tmp_path / "train_calls.jsonl").exists()
