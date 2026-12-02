"""``pgw endpoint env`` and ``pgw.sdk.endpoint``: a managed endpoint's address and access token by stack name.

No cloud calls: ``boto3`` is replaced by a stub that answers like CloudFormation and Secrets Manager.
"""

from __future__ import annotations

import shlex
import sys
import types
from typing import Any

import pytest
from click.testing import CliRunner

from pgw.cli import cli
from pgw.core.errors import ConfigError
from pgw.sdk import endpoint

URL = "http://pgw-ep-0a1b2c3d-0123456789abcdef.elb.us-east-2.amazonaws.com:8000/v1"
ARN = "arn:aws:secretsmanager:us-east-2:111122223333:secret:pgw-ep-endpoint-access-token-0a1b2c3d-AbCdEf"
TOKEN = "Zx9" * 14 + "Q"  # a made-up token of the stack's length (43)


class _DeniedError(Exception):
    def __init__(self) -> None:
        super().__init__("denied")
        self.response = {"Error": {"Code": "AccessDeniedException", "Message": f"no access to {ARN}"}}


class _Session:
    """What ``boto3.session.Session`` gives: two clients, and a record of what was asked."""

    def __init__(self, outputs: dict[str, str] | None, status: str = "CREATE_COMPLETE", deny: bool = False, **kw: Any):
        self.outputs, self.status, self.deny, self.kw = outputs, status, deny, kw
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def client(self, name: str) -> Any:
        return types.SimpleNamespace(describe_stacks=self._describe, get_secret_value=self._secret)

    def _describe(self, **kw: Any) -> dict[str, Any]:
        self.calls.append(("describe_stacks", kw))
        if self.outputs is None:
            raise _DeniedError()
        return {"Stacks": [{"StackStatus": self.status,
                            "Outputs": [{"OutputKey": k, "OutputValue": v} for k, v in self.outputs.items()]}]}

    def _secret(self, **kw: Any) -> dict[str, Any]:
        self.calls.append(("get_secret_value", kw))
        if self.deny:
            raise _DeniedError()
        return {"SecretString": TOKEN + "\n"}


def _boto3(monkeypatch: pytest.MonkeyPatch, **kw: Any) -> list[_Session]:
    made: list[_Session] = []

    def session(**given: Any) -> _Session:
        made.append(_Session(**kw, **given))
        return made[-1]

    monkeypatch.setitem(sys.modules, "boto3", types.SimpleNamespace(session=types.SimpleNamespace(Session=session)))
    return made


def test_env_prints_the_two_variables_openai_clients_read(monkeypatch: pytest.MonkeyPatch) -> None:
    made = _boto3(monkeypatch, outputs={"EndpointUrl": URL, "AccessTokenSecret": ARN, "Model": "default"})
    r = CliRunner().invoke(cli, ["endpoint", "env", "--stack", "pgw-ep-test1", "--region", "us-east-2"])
    assert r.exit_code == 0, r.output
    assert r.output == f"export OPENAI_BASE_URL={URL} OPENAI_API_KEY={TOKEN}\n"
    assert shlex.split(r.output) == ["export", f"OPENAI_BASE_URL={URL}", f"OPENAI_API_KEY={TOKEN}"]
    assert made[0].kw == {"region_name": "us-east-2", "profile_name": None}
    assert made[0].calls == [("describe_stacks", {"StackName": "pgw-ep-test1"}), ("get_secret_value", {"SecretId": ARN})]
    # the default stack name is the one the console's launch link fills in
    made.clear()
    assert CliRunner().invoke(cli, ["endpoint", "env"]).exit_code == 0
    assert made[0].calls[0] == ("describe_stacks", {"StackName": "pgw-ep-endpoint"})


def test_env_never_shows_the_token_on_a_terminal_unless_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    made = _boto3(monkeypatch, outputs={"EndpointUrl": URL, "AccessTokenSecret": ARN})
    monkeypatch.setattr(endpoint, "_on_terminal", lambda: True)
    r = CliRunner().invoke(cli, ["endpoint", "env", "--stack", "pgw-ep-test1"])
    assert r.exit_code == 2 and TOKEN not in r.output and not made  # nothing was even fetched
    assert 'eval "$(pgw endpoint env --stack pgw-ep-test1)"' in r.output
    r = CliRunner().invoke(cli, ["endpoint", "env", "--stack", "pgw-ep-test1", "--show"])
    assert r.exit_code == 0 and TOKEN in r.output


def test_an_endpoint_without_a_token_and_a_stack_that_is_not_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    ep = endpoint.stack_endpoint("s", session=_Session({"EndpointUrl": URL, "AccessTokenSecret": "none"}))
    assert ep.env() == {"OPENAI_BASE_URL": URL, "OPENAI_API_KEY": "not-needed"}
    with pytest.raises(ConfigError, match=r"no EndpointUrl output yet .*CREATE_IN_PROGRESS"):
        endpoint.stack_endpoint("s", session=_Session({}, status="CREATE_IN_PROGRESS"))
    # a failed AWS call is one line with AWS's error code: no ARN, no message body, no traceback
    _boto3(monkeypatch, outputs={"EndpointUrl": URL, "AccessTokenSecret": ARN}, deny=True)
    r = CliRunner().invoke(cli, ["endpoint", "env"])
    assert r.exit_code == 1 and "AccessDeniedException" in r.output and "Secrets Manager" in r.output
    assert ARN not in r.output and "Traceback" not in r.output
    _boto3(monkeypatch, outputs=None)
    r = CliRunner().invoke(cli, ["endpoint", "env"])
    assert r.exit_code == 1 and "reading the stack pgw-ep-endpoint: AccessDeniedException" in r.output


def test_the_token_is_not_in_the_objects_text_and_boto3_is_optional(monkeypatch: pytest.MonkeyPatch) -> None:
    ep = endpoint.stack_endpoint("s", session=_Session({"EndpointUrl": URL, "AccessTokenSecret": ARN}))
    assert ep.api_key == TOKEN and TOKEN not in repr(ep) and TOKEN not in str(ep)
    monkeypatch.setitem(sys.modules, "boto3", None)  # as on a machine without it: the import fails
    r = CliRunner().invoke(cli, ["endpoint", "env"])
    assert r.exit_code == 1 and "pip install boto3" in r.output and "Connect" in r.output


def test_from_stack_builds_an_openai_client(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}
    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=lambda **kw: seen.update(kw) or "client"))
    got = endpoint.from_stack("s", session=_Session({"EndpointUrl": URL, "AccessTokenSecret": ARN}), timeout=30)
    assert got == "client" and seen == {"base_url": URL, "api_key": TOKEN, "timeout": 30}
    monkeypatch.setitem(sys.modules, "openai", None)
    with pytest.raises(ConfigError, match="pip install openai"):
        endpoint.from_stack("s", session=_Session({"EndpointUrl": URL, "AccessTokenSecret": ARN}))
