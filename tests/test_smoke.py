import jobmatch


def test_package_imports():
    assert jobmatch.__version__


def test_judge_settings_fall_back_to_the_main_model():
    from jobmatch.config import Settings

    assert Settings(model="gen").for_judge().model == "gen"
    assert Settings(model="gen", judge_model="judge").for_judge().model == "judge"
    assert Settings(model="gen", judge_model="judge").model == "gen"  # original is unchanged


def test_run_cli_turns_a_quota_stop_into_exit_code_2(capsys):
    import pytest

    from jobmatch.cli import QUOTA_EXIT_CODE, run_cli
    from jobmatch.llm import QuotaExceededError

    def quota():
        raise QuotaExceededError("daily request quota exhausted")

    with pytest.raises(SystemExit) as e:
        run_cli(quota)
    assert e.value.code == QUOTA_EXIT_CODE
    assert "Re-run the same command later" in capsys.readouterr().err

    with pytest.raises(SystemExit) as ok:
        run_cli(lambda: None)
    assert ok.value.code == 0
    with pytest.raises(SystemExit) as bad:
        run_cli(lambda: 1)
    assert bad.value.code == 1


def test_judge_can_use_a_different_provider_without_touching_the_main_client():
    from jobmatch.config import Settings

    s = Settings(base_url="https://a/v1", api_key="key-a", model="gen",
                 judge_base_url="https://b/v1", judge_api_key="key-b", judge_model="judge")
    j = s.for_judge()
    assert (j.base_url, j.api_key, j.model) == ("https://b/v1", "key-b", "judge")
    assert (s.base_url, s.api_key, s.model) == ("https://a/v1", "key-a", "gen")  # unchanged

    same = Settings(base_url="https://a/v1", api_key="key-a", model="gen").for_judge()
    assert (same.base_url, same.api_key, same.model) == ("https://a/v1", "key-a", "gen")
