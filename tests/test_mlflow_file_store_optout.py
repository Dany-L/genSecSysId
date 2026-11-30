"""The MLflow file-store maintenance-mode opt-out.

From MLflow 3.16 a file-backed tracking URI (``./mlruns``, i.e.
``mlflow.tracking_uri: null``) raises ``MlflowException`` unless
``MLFLOW_ALLOW_FILE_STORE`` is set -- the file store is in maintenance mode and
the project pushes users toward a database backend.

Every run this project has produced lives in that file store, and several tools
read it directly (``reporting/runs.py``, the analysis notebooks), so the opt-out
is what keeps the existing history usable. It has to be applied at *every* entry
point that touches MLflow, because a single missed one fails the whole pipeline
at the point where it logs -- i.e. after training has already run.

Notebooks count as entry points. They build their own ``MlflowClient``, so nothing
in ``src/`` covers them, and the failure lands on the reader as a bare
``MlflowException`` in the connectivity cell.

These tests are about the wiring, not about MLflow's behaviour, so they neither
need a solver nor a tracking server.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from sysid.runs import allow_file_store

REPO = Path(__file__).resolve().parents[1]


class TestAllowFileStore:
    def test_sets_the_flag_when_unset(self, monkeypatch):
        monkeypatch.delenv("MLFLOW_ALLOW_FILE_STORE", raising=False)
        allow_file_store()
        assert os.environ["MLFLOW_ALLOW_FILE_STORE"] == "true"

    def test_does_not_override_an_explicit_choice(self, monkeypatch):
        monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "false")
        allow_file_store()
        assert os.environ["MLFLOW_ALLOW_FILE_STORE"] == "false"


class TestEntryPointsAreCovered:
    """Every MLflow entry point in src/ goes through ``allow_file_store`` or sets the flag."""

    @pytest.mark.parametrize("path", ["src/sysid/training/trainer.py", "src/sysid/runs.py",
                                      "src/sysid/reporting/runs.py",
                                      "scripts/generate_eval_table.py"])
    def test_calls_the_opt_out(self, path):
        src = (REPO / path).read_text()
        assert "allow_file_store()" in src or 'setdefault("MLFLOW_ALLOW_FILE_STORE"' in src, path


class TestItActuallyUnblocksTheClient:
    def test_file_store_client_works_in_a_clean_environment(self, tmp_path):
        """End to end in a subprocess with the variable unset, which is the
        state a fresh shell is in."""
        env = {k: v for k, v in os.environ.items() if k != "MLFLOW_ALLOW_FILE_STORE"}
        env["MLFLOW_DISABLE_AGENT_HINT"] = "1"
        code = (
            "from sysid.runs import allow_file_store; allow_file_store()\n"
            "import mlflow\n"
            f"mlflow.set_tracking_uri('file://{tmp_path}/mlruns')\n"
            "mlflow.set_experiment('optout-probe')\n"
            "import mlflow as m\n"
            "with m.start_run():\n"
            "    m.log_metric('x', 1.0)\n"
            "print('OK')\n"
        )
        r = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env,
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-800:]
        assert "OK" in r.stdout
        assert "maintenance mode" not in r.stderr


class TestNotebooksAreCovered:
    """The notebooks set their own tracking URI and build their own client.

    Discovered by scanning rather than listed by name: a new analysis notebook
    that copies the ``mlflow.set_tracking_uri(f"file://{mlflow_uri}")`` line
    from an existing one would otherwise reintroduce the failure silently, and
    the person hitting it is reading a traceback in a notebook cell rather than
    a log.
    """

    @staticmethod
    def _notebook_sources():
        import json

        for path in sorted((REPO / "notebooks").rglob("*.ipynb")):
            if ".ipynb_checkpoints" in str(path):
                continue
            nb = json.loads(path.read_text())
            code = "\n".join(
                "".join(c["source"])
                for c in nb.get("cells", [])
                if c.get("cell_type") == "code"
            )
            yield path, code

    def test_a_notebook_touching_mlflow_opts_out(self):
        missing = [
            path.relative_to(REPO)
            for path, code in self._notebook_sources()
            if "mlflow" in code and "allow_file_store()" not in code
        ]
        assert not missing, (
            f"notebooks touch MLflow but never call allow_file_store(): {missing}. "
            "A file-backed tracking URI raises there on MLflow >= 3.16."
        )

    def test_the_opt_out_precedes_the_first_client_use(self):
        """Order matters: the flag is read when the store is constructed, so a
        call placed after ``set_tracking_uri`` in the same cell is fine but one
        placed after the first client call is not. Checking against
        ``set_tracking_uri`` is the conservative line."""
        late = []
        for path, code in self._notebook_sources():
            if "allow_file_store()" not in code:
                continue
            uri_calls = [
                i for i, line in enumerate(code.splitlines())
                if "mlflow.set_tracking_uri" in line and not line.lstrip().startswith("#")
            ]
            if not uri_calls:
                continue
            optout = next(
                i for i, line in enumerate(code.splitlines())
                if "allow_file_store()" in line and not line.lstrip().startswith("#")
            )
            if optout > min(uri_calls):
                late.append(path.relative_to(REPO))
        assert not late, f"opt-out comes after the tracking URI is set in: {late}"
