from src.main import main


def test_main_runs(capsys):
    main()
    assert "setup OK" in capsys.readouterr().out
