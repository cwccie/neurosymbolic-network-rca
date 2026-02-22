"""Tests for the CLI interface."""

from click.testing import CliRunner

from neurosymbolic_network_rca.cli import cli


class TestCLI:
    """CLI command smoke tests."""

    def test_detect_runs(self) -> None:
        runner = CliRunner()
        result = runner.invoke(cli, ["detect", "--epochs", "20"])
        assert result.exit_code == 0
        assert "Anomaly Detection Results" in result.output

    def test_detect_json_output(self) -> None:
        runner = CliRunner()
        result = runner.invoke(cli, ["detect", "--epochs", "20", "--json-output"])
        assert result.exit_code == 0
        assert '"scenario"' in result.output

    def test_diagnose_runs(self) -> None:
        runner = CliRunner()
        result = runner.invoke(cli, ["diagnose", "--epochs", "20"])
        assert result.exit_code == 0
        assert "Root Cause Analysis" in result.output

    def test_diagnose_all_scenarios(self) -> None:
        runner = CliRunner()
        for scenario in ["link_failure", "device_failure", "misconfiguration", "congestion", "routing_loop"]:
            result = runner.invoke(cli, ["diagnose", "--scenario", scenario, "--epochs", "20"])
            assert result.exit_code == 0, f"Failed for scenario: {scenario}"

    def test_report_runs(self) -> None:
        runner = CliRunner()
        result = runner.invoke(cli, ["report", "--epochs", "20"])
        assert result.exit_code == 0
        assert "Comparison Report" in result.output
