"""A parked profile's verdict tells the user the way out (regression for #161443).

Discovery and the client already refuse a parked profile promptly; what was missing is the remedy:
the verdict reached the CLI as a bare ``profile_parked`` and the chat copy then guessed "couldn't
start the model connection … run ``hermes doctor``/``/model``", none of which unpark a profile.
"""
from __future__ import annotations

import asyncio
import json

import pytest


def _profile_home(tmp_path, name="beta"):
    """A named profile home under a ``.hermes`` root (``named_profile_home`` recognises it)."""
    root = tmp_path / ".hermes"
    home = root / "profiles" / name
    home.mkdir(parents=True, mode=0o700)
    (home / "config.yaml").write_text("model: gpt-4.1-mini\n", encoding="utf-8")
    return home


def _verdict(state, reason_code, detail=None):
    from hermes_cli.gateway_runtime import GatewayDiscovery

    return GatewayDiscovery(state, reason_code=reason_code, detail=detail)


def _connect_and_capture(monkeypatch, tmp_path, home, verdict):
    """Run ``connect_gateway`` against *verdict* and return the error it raised."""
    from hermes_cli import gateway_runtime
    from hermes_cli.gateway_client import GatewayUnavailableError, connect_gateway

    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(gateway_runtime, "ensure_gateway_runtime", lambda *a, **k: verdict)

    async def run():
        async with connect_gateway():
            raise AssertionError("a refused verdict never yields a client")

    with pytest.raises(GatewayUnavailableError) as caught:
        asyncio.run(run())
    return caught.value


def test_a_parked_profile_names_the_profile_and_the_host_start_command(monkeypatch, tmp_path):
    home = _profile_home(tmp_path)
    error = _connect_and_capture(
        monkeypatch, tmp_path, home,
        _verdict("inaccessible", "profile_parked", "duplicate Telegram token"))

    assert error.reason_code == "profile_parked"
    assert "duplicate Telegram token" in str(error)
    assert "profile 'beta' is parked" in str(error)
    assert "`hermes gateway start`" in str(error)


def test_the_remedy_reaches_the_cli_copy_that_renders_it(monkeypatch, tmp_path):
    """The chat panel truncates ordinary errors to one line; a gateway verdict keeps its whole
    message, so the remedy the user needs survives into the panel."""
    from hermes_cli.cli_chat_error_copy import agent_init_failure_message

    home = _profile_home(tmp_path)
    error = _connect_and_capture(
        monkeypatch, tmp_path, home,
        _verdict("inaccessible", "profile_parked", "duplicate Telegram token"))

    rendered = agent_init_failure_message(error)
    assert "profile_parked" in rendered
    assert "`hermes gateway start`" in rendered


@pytest.mark.parametrize("reason_code", ["runtime_start_failed", "deadline", None])
def test_other_verdicts_keep_their_exact_copy(monkeypatch, tmp_path, reason_code):
    """Only a park is a deliberate refusal: every other refusal reads as it did before."""
    home = _profile_home(tmp_path)
    error = _connect_and_capture(
        monkeypatch, tmp_path, home, _verdict("starting", reason_code, "sampled owner"))

    assert "is parked" not in str(error)
    assert str(error) == f"Gateway starting: {reason_code or 'not_ready'} (sampled owner)"


def test_the_default_home_is_never_told_it_is_parked(monkeypatch, tmp_path):
    """``profile_parked`` for a home that is not ``<root>/profiles/<name>`` invents nothing."""
    from hermes_cli.gateway_client import _parked_profile_remedy

    default_home = tmp_path / ".hermes"
    default_home.mkdir()
    (default_home / "config.yaml").write_text(json.dumps({"model": "gpt-4.1-mini"}), encoding="utf-8")

    assert _parked_profile_remedy("profile_parked", default_home) == ""
    assert _parked_profile_remedy("profile_parked", _profile_home(tmp_path, "alpha"))
