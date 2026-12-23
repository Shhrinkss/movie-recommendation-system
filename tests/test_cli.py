from src.cli import main


def test_cli_recommend_by_title(capsys):
    assert main(["recommend", "--title", "Inception", "--n", "3"]) == 0
    out = capsys.readouterr().out
    assert "Because you liked 'Inception'" in out
    assert "1." in out


def test_cli_recommend_for_user(capsys):
    assert main(["recommend-user", "--user", "user_01", "--n", "3"]) == 0
    assert "Top picks for user_01" in capsys.readouterr().out


def test_cli_hybrid(capsys):
    assert main(["hybrid", "--user", "user_01", "--n", "3"]) == 0
    assert "hybrid" in capsys.readouterr().out


def test_cli_evaluate(capsys):
    assert main(["evaluate", "--k", "5"]) == 0
    out = capsys.readouterr().out
    assert "RMSE" in out and "Precision@5" in out


def test_cli_unknown_title_returns_1(capsys):
    assert main(["recommend", "--title", "No Such Movie XYZ"]) == 1
    assert "Error:" in capsys.readouterr().err


def test_cli_unknown_user_returns_1(capsys):
    assert main(["recommend-user", "--user", "nobody"]) == 1
    assert "don't know user" in capsys.readouterr().err


def test_cli_list_movies(capsys):
    assert main(["list-movies"]) == 0
    assert "Inception" in capsys.readouterr().out
