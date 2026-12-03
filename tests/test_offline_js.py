"""
Runs tests/offline_js_check.js via Node, which loads the real ui/offline.js
(not a duplicated/ported copy) and exercises its safety-critical logic:
emergency detection and the offline triage red-flag hard-stop. This is the
only place that logic is verified — ui/offline.js has no other test coverage
since this project has no JS test framework, but this specific logic
(duplicated client-side specifically so it keeps working with zero network)
is too safety-relevant to leave unverified.
"""
import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_offline_js_safety_logic():
    script = Path(__file__).parent / "offline_js_check.js"
    result = subprocess.run(["node", str(script)], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "FAIL" not in result.stdout
