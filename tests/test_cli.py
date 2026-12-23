"""The `thresher` command-line interface."""

import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

import thresher
from thresher import algorithm
from thresher.cli import main

BASIC_CSV = "score,actual\n0.1,-1\n0.3,-1\n0.4,1\n0.7,1\n"


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


@pytest.fixture
def basic_csv(tmp_path: Path) -> Path:
    path = tmp_path / "scores.csv"
    path.write_text(BASIC_CSV)
    return path


def test_prints_the_threshold(runner: CliRunner, basic_csv: Path) -> None:
    result = runner.invoke(main, [str(basic_csv)])

    assert result.exit_code == 0
    # The bare number and nothing else, so the output can be piped onward.
    assert 0.3 <= float(result.output.strip()) < 0.4


def test_reads_stdin(runner: CliRunner) -> None:
    result = runner.invoke(main, ["-"], input=BASIC_CSV)

    assert result.exit_code == 0
    assert 0.3 <= float(result.output.strip()) < 0.4


@pytest.mark.parametrize("algorithm_name", ["exact", "hist", "ls", "grid", "sgrid", "gen", "sgd", "auto"])
def test_every_algorithm_is_selectable(runner: CliRunner, basic_csv: Path, algorithm_name: str) -> None:
    """`-a` has to reach the solver it names, and that solver has to answer for this data.

    Until 0.8.1 this compared the printed number to itself (#38). Now `-v` has to name the
    algorithm that ran, and the answer has to be one of the thresholds that separate the
    four rows. The three sampling solvers are made to read all of the data for that: at
    four rows their default ratios sample a single one, which says nothing about the
    other three.
    """
    args = [str(basic_csv), "-a", algorithm_name, "-v"]
    if algorithm_name in ("sgrid", "gen", "sgd"):
        args += ["-p", "stoch_ratio=1.0"]

    result = runner.invoke(main, args)

    assert result.exit_code == 0, result.output
    assert algorithm.retrieve_by_alias(algorithm_name).full_name in result.stderr
    assert 0.3 <= float(result.stdout.strip()) < 0.4


def test_custom_labels(runner: CliRunner, tmp_path: Path) -> None:
    path = tmp_path / "zero_one.csv"
    path.write_text("score,actual\n0.1,0\n0.3,0\n0.4,1\n0.7,1\n")

    result = runner.invoke(main, [str(path), "--labels", "0,1"])

    assert result.exit_code == 0
    assert 0.3 <= float(result.output.strip()) < 0.4


def test_no_header_and_custom_separator(runner: CliRunner, tmp_path: Path) -> None:
    path = tmp_path / "scores.tsv"
    path.write_text("0.1\t-1\n0.3\t-1\n0.4\t1\n0.7\t1\n")

    result = runner.invoke(main, [str(path), "--sep", "\t", "--no-header"])

    assert result.exit_code == 0
    assert 0.3 <= float(result.output.strip()) < 0.4


def test_columns_selected_by_name(runner: CliRunner, tmp_path: Path) -> None:
    path = tmp_path / "wide.csv"
    path.write_text("id,actual,note,score\n1,-1,a,0.1\n2,-1,b,0.3\n3,1,c,0.4\n4,1,d,0.7\n")

    result = runner.invoke(main, [str(path), "--score-column", "score", "--label-column", "actual"])

    assert result.exit_code == 0
    assert 0.3 <= float(result.output.strip()) < 0.4


def test_algorithm_params_are_passed_through(runner: CliRunner, basic_csv: Path) -> None:
    """`-p n_jobs=2` has to reach linear search, which says so when it runs in parallel.

    Asserting that the answer was non-negative proved nothing, since the same command
    without the option prints the same answer (#38). The parallel path announces itself
    and the sequential one does not, so the report is what tells the two apart.
    """
    result = runner.invoke(main, [str(basic_csv), "-a", "ls", "-p", "n_jobs=2", "-v"])

    assert result.exit_code == 0, result.output
    assert "running in parallel" in result.stderr
    assert float(result.stdout.strip()) == pytest.approx(0.35)


def test_a_param_value_arrives_as_a_number(runner: CliRunner, basic_csv: Path) -> None:
    """The value has to reach the solver too, and typed - not only the key.

    A grid of `10**0 + 1` points has only the two ends of the data to choose from and
    picks the lower one, where the default grid of 101 points lands between 0.3 and 0.4.
    The coarse answer is reachable only if `0` arrived as an integer exponent.
    """
    coarse = runner.invoke(main, [str(basic_csv), "-a", "grid", "-p", "no_of_decimal_places=0"])

    assert coarse.exit_code == 0, coarse.output
    assert float(coarse.stdout.strip()) == pytest.approx(0.1)


def test_list_algorithms(runner: CliRunner) -> None:
    result = runner.invoke(main, ["--list-algorithms"])

    assert result.exit_code == 0
    for name in algorithm.available_algorithms:
        assert name in result.output


def test_version(runner: CliRunner) -> None:
    result = runner.invoke(main, ["--version"])

    assert result.exit_code == 0
    assert "thresher" in result.output
    # The command and the library must report the same version - both read the
    # distribution metadata, and `thresher.__version__` exists so that fact is importable.
    assert thresher.__version__ in result.output


class TestErrors:
    """Bad input should explain itself, and say so in command-line terms."""

    def test_unknown_algorithm_points_at_the_flag(self, runner: CliRunner, basic_csv: Path) -> None:
        result = runner.invoke(main, [str(basic_csv), "-a", "does-not-exist"])

        assert result.exit_code == 1
        assert "does-not-exist" in result.output
        # not the Python API advice the library exception carries
        assert "--list-algorithms" in result.output
        assert "get_supported_algorithms()" not in result.output

    def test_unmapped_labels_point_at_the_flag(self, runner: CliRunner, tmp_path: Path) -> None:
        path = tmp_path / "zero_one.csv"
        path.write_text("score,actual\n0.1,0\n0.7,1\n")

        result = runner.invoke(main, [str(path)])

        assert result.exit_code == 1
        assert "--labels" in result.output
        assert "Thresher(labels=" not in result.output

    def test_label_outside_the_given_pair(self, runner: CliRunner) -> None:
        data = "score,actual\n0.1,0\n0.4,2\n0.7,1\n"
        result = runner.invoke(main, ["-", "--labels", "0,1"], input=data)

        assert result.exit_code == 1
        assert "Error:" in result.output
        assert "--labels" in result.output
        assert "map_labels" not in result.output

    def test_single_class(self, runner: CliRunner, tmp_path: Path) -> None:
        path = tmp_path / "one_class.csv"
        path.write_text("score,actual\n0.1,-1\n0.2,-1\n")

        result = runner.invoke(main, [str(path)])

        assert result.exit_code == 1
        assert "single class" in result.output

    def test_missing_file(self, runner: CliRunner, tmp_path: Path) -> None:
        result = runner.invoke(main, [str(tmp_path / "absent.csv")])

        assert result.exit_code == 2
        assert "does not exist" in result.output

    def test_too_few_columns(self, runner: CliRunner, tmp_path: Path) -> None:
        path = tmp_path / "one_column.csv"
        path.write_text("score\n0.1\n0.2\n")

        result = runner.invoke(main, [str(path)])

        assert result.exit_code == 2
        assert "--label-column" in result.output

    def test_unknown_column(self, runner: CliRunner, basic_csv: Path) -> None:
        result = runner.invoke(main, [str(basic_csv), "--score-column", "nope"])

        assert result.exit_code == 2
        assert "nope" in result.output

    def test_empty_input(self, runner: CliRunner, tmp_path: Path) -> None:
        path = tmp_path / "empty.csv"
        path.write_text("score,actual\n")

        result = runner.invoke(main, [str(path)])

        assert result.exit_code == 1
        assert "no rows" in result.output

    @pytest.mark.parametrize("bad", ["n_jobs", "=4", ""])
    def test_malformed_param(self, runner: CliRunner, basic_csv: Path, bad: str) -> None:
        result = runner.invoke(main, [str(basic_csv), "-p", bad])

        assert result.exit_code == 2
        assert "key=value" in result.output

    @pytest.mark.parametrize("bad", ["0", "0,1,2"])
    def test_malformed_labels(self, runner: CliRunner, basic_csv: Path, bad: str) -> None:
        result = runner.invoke(main, [str(basic_csv), "--labels", bad])

        assert result.exit_code == 2
        assert "two comma-separated" in result.output


class TestOptionParsing:
    """Values arrive as strings and have to be coerced to what the algorithms expect."""

    @pytest.mark.parametrize(
        ("pair", "expected"),
        [
            ("n_jobs=4", 4),
            ("stoch_ratio=0.1", 0.1),
            ("reshuffle=true", True),
            ("reshuffle=False", False),
            ("some_name=abc", "abc"),
        ],
    )
    def test_param_values_are_coerced(self, pair: str, expected: object) -> None:
        from thresher.cli import _parse_params

        key = pair.split("=")[0]
        parsed = _parse_params((pair,))

        assert parsed[key] == expected
        assert isinstance(parsed[key], type(expected))

    def test_repeated_params_accumulate(self) -> None:
        from thresher.cli import _parse_params

        assert _parse_params(("a=1", "b=2.5")) == {"a": 1, "b": 2.5}

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [("0,1", (0, 1)), ("no,yes", ("no", "yes")), (" -1 , 1 ", (-1, 1))],
    )
    def test_labels_are_parsed_and_coerced(self, raw: str, expected: tuple[object, object]) -> None:
        from thresher.cli import _parse_labels

        assert _parse_labels(raw) == expected

    def test_no_labels_option_means_none(self) -> None:
        from thresher.cli import _parse_labels

        assert _parse_labels(None) is None


class TestColumnSelection:
    def test_columns_selected_by_index(self, runner: CliRunner, tmp_path: Path) -> None:
        path = tmp_path / "wide.csv"
        path.write_text("id,actual,note,score\n1,-1,a,0.1\n2,-1,b,0.3\n3,1,c,0.4\n4,1,d,0.7\n")

        result = runner.invoke(main, [str(path), "--score-column", "3", "--label-column", "1"])

        assert result.exit_code == 0, result.output
        assert 0.3 <= float(result.output.strip()) < 0.4

    def test_string_labels_from_a_file(self, runner: CliRunner, tmp_path: Path) -> None:
        path = tmp_path / "words.csv"
        path.write_text("score,actual\n0.1,no\n0.3,no\n0.4,yes\n0.7,yes\n")

        result = runner.invoke(main, [str(path), "--labels", "no,yes"])

        assert result.exit_code == 0, result.output
        assert 0.3 <= float(result.output.strip()) < 0.4


class TestBackendOption:
    def test_local_backend_flag(self, runner: CliRunner, basic_csv: Path) -> None:
        result = runner.invoke(main, [str(basic_csv), "--backend", "local"])

        assert result.exit_code == 0
        assert 0.3 <= float(result.output.strip()) < 0.4

    def test_ray_without_the_extra_explains_how_to_install_it(
        self, runner: CliRunner, basic_csv: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, "ray", None)

        result = runner.invoke(main, [str(basic_csv), "--backend", "ray"])

        assert result.exit_code == 1
        assert "thresher-py[ray]" in result.output
        assert "--backend local" in result.output
        assert "backend='local'" not in result.output

    def test_unknown_backend_is_rejected_by_the_parser(self, runner: CliRunner, basic_csv: Path) -> None:
        result = runner.invoke(main, [str(basic_csv), "--backend", "nope"])

        assert result.exit_code == 2
        assert "local" in result.output and "ray" in result.output


class TestVerbosity:
    """`-v`, `-vv`, `-q` and `--verbosity` all set the same thing.

    The command line is a program rather than a library, so it configures loguru itself:
    the level and the message, on stderr, leaving stdout for the threshold.
    """

    def test_verbose_reports_the_row_count(self, runner: CliRunner, basic_csv: Path) -> None:
        result = runner.invoke(main, [str(basic_csv), "--verbose"])

        assert result.exit_code == 0
        assert "Read 4 rows" in result.output

    def test_silent_by_default(self, runner: CliRunner, basic_csv: Path) -> None:
        result = runner.invoke(main, [str(basic_csv)])

        assert result.exit_code == 0
        # The bare number and nothing else, which is what makes it pipeable.
        assert float(result.output.strip()) == pytest.approx(0.35)

    def test_the_report_goes_to_stderr_and_the_answer_to_stdout(
        self, runner: CliRunner, basic_csv: Path
    ) -> None:
        result = runner.invoke(main, [str(basic_csv), "-v"])

        assert result.exit_code == 0
        assert float(result.stdout.strip()) == pytest.approx(0.35)
        assert "Read 4 rows" in result.stderr

    def test_one_v_says_what_the_run_is_doing(self, runner: CliRunner, basic_csv: Path) -> None:
        result = runner.invoke(main, [str(basic_csv), "-v"])

        assert "INFO" in result.output
        assert "DEBUG" not in result.output

    def test_two_vs_say_every_step_of_it(self, runner: CliRunner, basic_csv: Path) -> None:
        result = runner.invoke(main, [str(basic_csv), "-a", "sgd", "-vv"])

        assert "DEBUG" in result.output

    def test_more_vs_than_there_are_levels_is_not_an_error(self, runner: CliRunner, basic_csv: Path) -> None:
        result = runner.invoke(main, [str(basic_csv), "-vvvvv"])

        assert result.exit_code == 0

    def test_the_level_can_be_named_outright(self, runner: CliRunner, basic_csv: Path) -> None:
        result = runner.invoke(main, [str(basic_csv), "--verbosity", "info"])

        assert result.exit_code == 0
        assert "Read 4 rows" in result.output

    def test_an_unknown_level_is_refused_by_the_parser(self, runner: CliRunner, basic_csv: Path) -> None:
        result = runner.invoke(main, [str(basic_csv), "--verbosity", "chatty"])

        assert result.exit_code == 2
        assert "debug" in result.output, "the choices should be listed"

    def test_quiet_silences_the_slow_algorithm_warning(self, runner: CliRunner, tmp_path: Path) -> None:
        """The one thing the command says without being asked.

        `ls` is comfortable to about 10,000 rows, so this crosses it deliberately - the
        warning is the point, and `-q` is the way to turn it off.
        """
        threshold = algorithm.available_algorithms["ls"].data_vol_thresh
        rows = "\n".join(
            f"{i / (threshold + 200)},{-1 if i < (threshold + 200) // 2 else 1}"
            for i in range(threshold + 200)
        )
        path = tmp_path / "big.csv"
        path.write_text(f"score,actual\n{rows}\n")

        noisy = runner.invoke(main, [str(path), "-a", "ls"])
        quiet = runner.invoke(main, [str(path), "-a", "ls", "-q"])

        assert "likely to be slow" in noisy.output
        assert "likely to be slow" not in quiet.output
        assert quiet.exit_code == 0

    def test_quiet_beats_verbose_because_it_is_the_one_that_takes_something_away(
        self, runner: CliRunner, basic_csv: Path
    ) -> None:
        result = runner.invoke(main, [str(basic_csv), "-vv", "-q"])

        assert result.exit_code == 0
        assert "Read 4 rows" not in result.output

    def test_it_does_not_leave_the_library_configured_afterwards(
        self, runner: CliRunner, basic_csv: Path, logs: list[str]
    ) -> None:
        """The command sets the level process-wide, which is a program's business.

        Importable as `thresher.cli.main`, though - the suite calls it that way - so what
        it leaves behind matters. A handler of its own is fine; taking out one somebody
        else added is not, and this fixture's sink is exactly such a one.
        """
        runner.invoke(main, [str(basic_csv), "-vv"])

        assert logs, "the command line removed a handler that was not its own"

    def test_the_library_still_reports_on_stderr_afterwards(
        self, runner: CliRunner, basic_csv: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """The console handler is put back the way it was found.

        The command replaces loguru's default handler with a compact one for the length of
        an invocation. Leaving it removed would silence loguru for whatever called the
        command - which, in-process, is an ordinary Python program.
        """
        runner.invoke(main, [str(basic_csv), "-v"])
        capsys.readouterr()

        thresher.Thresher(verbosity="info").optimize_threshold([0.1, 0.3, 0.4, 0.7], [-1, -1, 1, 1])

        assert "Exact sweep" in capsys.readouterr().err

    def test_the_level_it_set_does_not_outlive_the_invocation(
        self, runner: CliRunner, basic_csv: Path, logs: list[str]
    ) -> None:
        runner.invoke(main, [str(basic_csv), "-vv"])
        spoken = len(logs)

        thresher.Thresher().optimize_threshold([0.1, 0.3, 0.4, 0.7], [-1, -1, 1, 1])

        assert len(logs) == spoken, "the command line left the library verbose"


class TestProgressOption:
    def test_a_bar_is_drawn_when_it_is_asked_for(self, runner: CliRunner, basic_csv: Path) -> None:
        result = runner.invoke(main, [str(basic_csv), "--progress"])

        assert result.exit_code == 0
        assert "100.0%" in result.stderr

    def test_the_bar_does_not_reach_the_answer(self, runner: CliRunner, basic_csv: Path) -> None:
        """It goes to stderr, so `thresher scores.csv --progress > out` still works."""
        result = runner.invoke(main, [str(basic_csv), "--progress"])

        assert float(result.stdout.strip()) == pytest.approx(0.35)

    def test_no_bar_unless_it_is_asked_for(self, runner: CliRunner, basic_csv: Path) -> None:
        result = runner.invoke(main, [str(basic_csv)])

        assert "%" not in result.output


class TestOutputAndFailures:
    def test_unreadable_input_is_reported(self, runner: CliRunner, tmp_path: Path) -> None:
        """A file with nothing in it at all, which pandas refuses outright.

        Distinct from a header-only file, which parses fine into zero rows and is caught
        later by the "no rows to optimize over" check.
        """
        path = tmp_path / "empty_file.csv"
        path.write_text("")

        result = runner.invoke(main, [str(path)])

        assert result.exit_code == 1
        assert "could not read" in result.output
