"""Connect to a managed endpoint (the CloudFormation stack of ``deploy/aws/customer``) by its stack name.

The stack's outputs name the endpoint's address (``EndpointUrl``) and the secret that holds its access token
(``AccessTokenSecret``). This module reads both with the caller's own AWS credentials, so that nobody has to
copy a token by hand::

    eval "$(pgw endpoint env --stack pgw-ep-endpoint)"     # sets OPENAI_BASE_URL and OPENAI_API_KEY
    python my_app.py                                       # existing OpenAI code, unchanged

    from pgw.sdk.endpoint import from_stack                # or, in Python
    client = from_stack("pgw-ep-endpoint")                 # an openai.OpenAI for the endpoint

``boto3`` (and ``openai`` for :func:`from_stack`) are imported only here and only when used: neither is a
dependency of the client library. Nothing is sent to PGW, and the token is never logged.
"""

from __future__ import annotations

import shlex
import sys
from dataclasses import dataclass
from typing import Any

import click

from pgw.cli._common import handle_errors
from pgw.core.errors import ConfigError

__all__ = ["DEFAULT_STACK", "StackEndpoint", "endpoint_group", "from_stack", "stack_endpoint"]

#: The stack name the console's launch link fills in.
DEFAULT_STACK = "pgw-ep-endpoint"
#: What an OpenAI client sends as its key when the endpoint asks for none (the client refuses an empty one).
NO_TOKEN = "not-needed"  # noqa: S105 - a placeholder, not a secret


@dataclass(frozen=True)
class StackEndpoint:
    """Where a managed endpoint is and what to present to it."""

    base_url: str
    api_key: str = ""  # the access token; NO_TOKEN when the endpoint asks for none

    def __repr__(self) -> str:  # the token never reaches a log or a traceback through this object
        return f"StackEndpoint(base_url={self.base_url!r}, api_key=<hidden>)"

    def env(self) -> dict[str, str]:
        """The two variables every OpenAI client reads."""
        return {"OPENAI_BASE_URL": self.base_url, "OPENAI_API_KEY": self.api_key}


def _session(region: str | None, profile: str | None) -> Any:
    try:
        import boto3
    except ImportError as exc:
        raise ConfigError("this needs the AWS SDK for Python: pip install boto3 (or use the stack's Connect "
                          "output, which needs only the AWS command line)") from exc
    return boto3.session.Session(region_name=region, profile_name=profile)


def _aws(what: str, call: Any, **kw: Any) -> Any:
    """One AWS call; a failure becomes one line that names the step and AWS's reason, never a value."""
    try:
        return call(**kw)
    except Exception as exc:
        err = getattr(exc, "response", None)
        code = err.get("Error", {}).get("Code", "") if isinstance(err, dict) else ""
        raise ConfigError(f"{what}: {code or type(exc).__name__}. Check that you are signed in to the AWS account "
                          "and region of the stack and may read it.") from None


def stack_endpoint(stack: str = DEFAULT_STACK, *, region: str | None = None, profile: str | None = None,
                   session: Any = None) -> StackEndpoint:
    """Read the endpoint's address and access token with the caller's own AWS credentials.

    ``session`` is a ``boto3.session.Session`` (default: one for ``region`` and ``profile``, which default to the
    usual AWS settings of the environment). The caller needs ``cloudformation:DescribeStacks`` on the stack and
    ``secretsmanager:GetSecretValue`` on its token secret.
    """
    session = session or _session(region, profile)
    reply = _aws(f"reading the stack {stack}", session.client("cloudformation").describe_stacks, StackName=stack)
    stacks = reply.get("Stacks") or []
    if not stacks:
        raise ConfigError(f"no stack named {stack} in this account and region")
    out = {o.get("OutputKey"): o.get("OutputValue") for o in stacks[0].get("Outputs") or []}
    url = out.get("EndpointUrl")
    if not url:
        status = stacks[0].get("StackStatus", "unknown")
        raise ConfigError(f"the stack {stack} has no EndpointUrl output yet (its status is {status}); "
                          "wait until it is complete")
    secret = out.get("AccessTokenSecret") or "none"
    if secret == "none":  # noqa: S105 - the output's word for "no token", not a secret
        return StackEndpoint(url, NO_TOKEN)
    reply = _aws("reading the access token from Secrets Manager", session.client("secretsmanager").get_secret_value,
                 SecretId=secret)
    token = (reply.get("SecretString") or "").strip()
    if not token:
        raise ConfigError("the access token's secret is empty")
    return StackEndpoint(url, token)


def from_stack(stack: str = DEFAULT_STACK, *, region: str | None = None, profile: str | None = None,
               session: Any = None, **client_kw: Any) -> Any:
    """An ``openai.OpenAI`` client for the stack's endpoint (``client_kw`` goes to its constructor)."""
    try:
        import openai
    except ImportError as exc:
        raise ConfigError("this needs the OpenAI client: pip install openai") from exc
    ep = stack_endpoint(stack, region=region, profile=profile, session=session)
    return openai.OpenAI(base_url=ep.base_url, api_key=ep.api_key, **client_kw)


def _on_terminal() -> bool:
    return sys.stdout.isatty()


@click.group("endpoint")
def endpoint_group() -> None:
    """A managed endpoint in your own AWS account: connect to it by its stack name."""


@endpoint_group.command("env")
@click.option("--stack", default=DEFAULT_STACK, show_default=True, help="Name of the endpoint's CloudFormation stack")
@click.option("--region", default=None, help="AWS region of the stack (default: your AWS settings)")
@click.option("--profile", default=None, help="AWS profile to sign in with (default: your AWS settings)")
@click.option("--show", is_flag=True, help="Print the line, token included, even to a terminal")
@handle_errors
def env_cmd(stack: str, region: str | None, profile: str | None, show: bool) -> None:
    """Print ``export OPENAI_BASE_URL=... OPENAI_API_KEY=...`` for the endpoint.

    Use it as  eval "$(pgw endpoint env --stack NAME)"  and existing OpenAI code needs no change. The address and
    the access token are read from the stack and from your Secrets Manager with your own AWS sign-in.
    """
    if _on_terminal() and not show:  # do not put the token on a screen or into a scrollback by accident
        more = "".join(f" --{k} {shlex.quote(v)}" for k, v in (("region", region), ("profile", profile)) if v)
        click.echo("This prints the access token. Run it so that the shell takes it without showing it:\n\n"
                   f'  eval "$(pgw endpoint env --stack {shlex.quote(stack)}{more})"\n\n'
                   "or add --show to print it here.", err=True)
        raise SystemExit(2)
    ep = stack_endpoint(stack, region=region, profile=profile)
    click.echo("export " + " ".join(f"{k}={shlex.quote(v)}" for k, v in ep.env().items()))
