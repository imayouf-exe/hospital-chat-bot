"""
Runs tests/booking_status_escape_check.js via Node, which extracts and
exercises the real ui/booking_status.html's escapeHtml() (not a duplicated
copy) against XSS-shaped inputs. Found live (2026-10-20, round-2 sweep):
this page built card.innerHTML directly from POST /booking/lookup's
response fields with no escaping at all -- the same stored-XSS shape
ui/staff_dashboard.html already fixed for ticket fields, never ported here.
"""
import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_booking_status_escape_html():
    script = Path(__file__).parent / "booking_status_escape_check.js"
    result = subprocess.run(["node", str(script)], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "FAIL" not in result.stdout
