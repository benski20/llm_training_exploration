"""Static checks of the customer-side AWS launch template (deploy/aws/customer): no cloud calls, no credentials.

The template has not been launched for real. These tests keep it parseable and keep the contract its README
states: four visible parameters, the API key only by the name of a secret, the gateway's port open to private
addresses only, IMDSv2, bootstrap scripts that are valid shell and use CLI commands and options that exist.
``cfn-lint`` runs when it is installed (1.61.0 passed when this was written).
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml
from click.testing import CliRunner

DIR = Path(__file__).resolve().parents[2] / "deploy" / "aws" / "customer"
TEMPLATE = DIR / "pgw-customer.yaml"


class _Cfn(yaml.SafeLoader):
    """YAML with CloudFormation's short intrinsic tags (``!Ref x`` -> ``{"Ref": x}``)."""


def _tag(loader: yaml.SafeLoader, suffix: str, node: yaml.Node) -> Any:
    name = suffix if suffix in ("Ref", "Condition") else f"Fn::{suffix}"
    if isinstance(node, yaml.ScalarNode):
        return {name: loader.construct_scalar(node)}
    if isinstance(node, yaml.SequenceNode):
        return {name: loader.construct_sequence(node, deep=True)}
    return {name: loader.construct_mapping(node, deep=True)}  # type: ignore[arg-type]


_Cfn.add_multi_constructor("!", _tag)


@pytest.fixture(scope="module")
def tpl() -> dict[str, Any]:
    data = yaml.load(TEMPLATE.read_text(encoding="utf-8"), Loader=_Cfn)  # noqa: S506 - a SafeLoader subclass
    assert isinstance(data, dict)
    return data


def _user_data(tpl: dict[str, Any], resource: str) -> str:
    sub = tpl["Resources"][resource]["Properties"]["LaunchTemplateData"]["UserData"]["Fn::Base64"]["Fn::Sub"]
    return str(sub[0] if isinstance(sub, list) else sub)


def test_template_parses_and_has_the_sections(tpl: dict[str, Any]) -> None:
    assert tpl["AWSTemplateFormatVersion"] == "2010-09-09"
    assert {"Parameters", "Resources", "Outputs", "Mappings", "Conditions", "Metadata"} <= set(tpl)
    types = {k: v["Type"] for k, v in tpl["Resources"].items()}
    assert types["Gateway"] == "AWS::EC2::Instance" and types["GatewaySecurityGroup"] == "AWS::EC2::SecurityGroup"
    assert types["MaskBoxGroup"] == "AWS::AutoScaling::AutoScalingGroup"
    assert set(tpl["Outputs"]) == {"Endpoint", "Result", "Model"}
    assert "NOT YET LAUNCHED" in tpl["Description"]
    # every Ref and GetAtt names something that exists
    names = set(tpl["Parameters"]) | set(tpl["Resources"]) | {"AWS::Region", "AWS::StackName", "AWS::AccountId",
                                                              "AWS::Partition"}

    def walk(x: Any) -> None:
        if isinstance(x, dict):
            if "Ref" in x:
                assert x["Ref"] in names, x
            if "Fn::GetAtt" in x:
                att = x["Fn::GetAtt"]
                assert (att.split(".")[0] if isinstance(att, str) else att[0]) in names, x
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(tpl["Resources"])
    walk(tpl["Outputs"])
    text = TEMPLATE.read_text(encoding="utf-8")
    for ref in re.findall(r"\$\{([A-Za-z][A-Za-z0-9:.]*)\}", text):
        assert ref.split(".")[0] in names | {"FetchKey"}, ref


def test_four_visible_parameters_everything_else_has_a_default(tpl: dict[str, Any]) -> None:
    groups = tpl["Metadata"]["AWS::CloudFormation::Interface"]["ParameterGroups"]
    assert groups[0]["Parameters"] == ["VpcId", "SubnetId", "Size", "ApiKeySecretName"]
    assert groups[1]["Label"]["default"].startswith("Advanced")
    params = tpl["Parameters"]
    assert set(groups[0]["Parameters"]) | set(groups[1]["Parameters"]) == set(params)
    required = {k for k, v in params.items() if "Default" not in v}
    assert required == {"VpcId", "SubnetId", "ApiKeySecretName"}  # Size has a default too
    assert params["Size"]["AllowedValues"] == ["Small", "Medium", "Large"] and params["Size"]["Default"] == "Medium"
    for v in params.values():
        assert v.get("Description")
    sizes = tpl["Mappings"]["Sizes"]
    assert set(sizes) == {"Small", "Medium", "Large"}
    for s in sizes.values():  # AMX-capable types only (c7i or newer Intel generations)
        assert re.fullmatch(r"[cmr][78]i\.\d*x?large", s["GatewayType"]), s
    assert params["MaskWorkers"]["Default"] == 0  # the mask box is opt-in
    # no placement group anywhere: nothing may depend on one
    assert "PlacementGroup" not in TEMPLATE.read_text(encoding="utf-8")


def test_the_api_key_is_named_never_held(tpl: dict[str, Any]) -> None:
    text = TEMPLATE.read_text(encoding="utf-8")
    assert not re.search(r"pgw_(live|test)_[A-Za-z0-9]", text)
    assert "NoEcho" not in text  # there is no secret parameter at all: only the secret's name
    p = tpl["Parameters"]["ApiKeySecretName"]
    assert "never the key" in p["Description"]
    gw = _user_data(tpl, "GatewayTemplate")
    assert "--api-key-file /run/pgw-gateway/api-key" in gw and "PGW_API_KEY" not in gw
    fetch = tpl["Resources"]["GatewayTemplate"]["Properties"]["LaunchTemplateData"]["UserData"]["Fn::Base64"][
        "Fn::Sub"][1]["FetchKey"]["Fn::If"]
    assert "secretsmanager get-secret-value" in fetch[1]["Fn::Sub"] and "--with-decryption" in fetch[2]["Fn::Sub"]
    # the gateway's role reads that one secret (or parameter) and the stack's own parameters, nothing else
    stmts = tpl["Resources"]["GatewayRole"]["Properties"]["Policies"][0]["PolicyDocument"]["Statement"]
    key = stmts[0]["Fn::If"]
    assert key[1]["Action"] == "secretsmanager:GetSecretValue" and "${ApiKeySecretName}" in key[1]["Resource"]["Fn::Sub"]
    assert key[2]["Action"] == "ssm:GetParameter" and "*" not in key[2]["Resource"]["Fn::Sub"]
    assert stmts[1]["Resource"]["Fn::Sub"].endswith("parameter/pgw/${AWS::StackName}/*")


def test_network_rules(tpl: dict[str, Any]) -> None:
    sg = tpl["Resources"]["GatewaySecurityGroup"]["Properties"]
    private, single = sg["SecurityGroupIngress"]["Fn::If"][1:]
    assert [r["CidrIp"] for r in private] == ["10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"]
    assert single[0]["CidrIp"] == {"Ref": "AllowedCidr"}
    for r in [*private, *single]:  # only the gateway's port, never from everywhere
        assert r["FromPort"] == r["ToPort"] == {"Ref": "GatewayPort"} and r["CidrIp"] != "0.0.0.0/0"
    egress = sg["SecurityGroupEgress"]
    assert len(egress) == 2 and egress[0]["CidrIp"] == {"Ref": "ProviderCidr"}
    assert egress[1]["FromPort"] == egress[1]["ToPort"] == 443
    # the mask box takes connections from the gateway's security group only
    ing = tpl["Resources"]["MaskBoxFromGateway"]["Properties"]
    assert ing["SourceSecurityGroupId"] == {"Ref": "GatewaySecurityGroup"} and ing["FromPort"] == 8470
    assert "SecurityGroupIngress" not in tpl["Resources"]["MaskBoxSecurityGroup"]["Properties"]
    for name in ("GatewayTemplate", "MaskBoxTemplate"):
        data = tpl["Resources"][name]["Properties"]["LaunchTemplateData"]
        assert data["MetadataOptions"]["HttpTokens"] == "required"
        assert data["BlockDeviceMappings"][0]["Ebs"]["Encrypted"] is True
    for name in ("MaskBoxSecurityGroup", "MaskBoxFromGateway", "GatewayToMaskBox", "MaskBoxRole", "MaskBoxProfile",
                 "MaskBoxTemplate", "MaskBoxGroup"):
        assert tpl["Resources"][name]["Condition"] == "WithMaskBox"


def _shell(script: str) -> str:
    """The user data as the shell sees it: ``${Name}`` of Fn::Sub replaced by a plain word."""
    return re.sub(r"\$\{[A-Za-z][A-Za-z0-9:.]*\}", "X", script)


@pytest.mark.parametrize("resource", ["GatewayTemplate", "MaskBoxTemplate"])
def test_bootstrap_scripts_are_valid_shell(tpl: dict[str, Any], resource: str, tmp_path: Path) -> None:
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash is not installed")
    script = _user_data(tpl, resource)
    assert script.startswith("#!/bin/bash\n") and "set -Euo pipefail" in script
    assert "${!" not in script and "set -x" not in script  # nothing echoes commands (they could carry a secret)
    f = tmp_path / "user-data.sh"
    f.write_text(_shell(script))
    r = subprocess.run([bash, "-n", str(f)], capture_output=True, text=True, check=False)  # noqa: S603
    assert r.returncode == 0, r.stderr
    # the script written by a heredoc is checked on its own too
    inner = re.search(r"<<'SCRIPT'\n(.*?)\nSCRIPT\n", _shell(script), re.S)
    if resource == "GatewayTemplate":
        assert inner is not None
        g = tmp_path / "fetch.sh"
        g.write_text(inner.group(1))
        r = subprocess.run([bash, "-n", str(g)], capture_output=True, text=True, check=False)  # noqa: S603
        assert r.returncode == 0, r.stderr


def test_bootstrap_uses_commands_and_options_that_exist(tpl: dict[str, Any]) -> None:
    from pgw.cli import cli

    gw, box = _user_data(tpl, "GatewayTemplate"), _user_data(tpl, "MaskBoxTemplate")
    # the order matters: the root helper first (so the setup finds the idle states held), then setup, then the service
    assert gw.index("pgw sdk hold-idle --install") < gw.index("pgw setup --model") < gw.index("pgw sdk serve ")
    assert "ExecStartPre=+/usr/local/sbin/pgw-fetch-secrets" in gw and "User=pgw" in gw
    assert "cfn-signal -e 0" in gw and "cfn-signal -e 1" in gw
    used = {
        ("setup",): ["--model", "--api-key-file"],
        ("sdk", "serve"): ["--host", "--port", "--model", "--api-key-file"],
        ("sdk", "hold-idle"): ["--install"],
        ("maskbox", "serve"): ["--source", "--model", "--allow-cpu", "--listen", "--advertise", "--state"],
        ("maskbox", "pairing-code"): ["--max-uses", "--expires-in", "--state"],
    }
    runner = CliRunner()
    for path, options in used.items():
        text = gw if path[0] != "maskbox" else box
        assert "pgw " + " ".join(path) in text, path
        r = runner.invoke(cli, [*path, "--help"])
        assert r.exit_code == 0, r.output
        for opt in options:
            assert opt in r.output, (path, opt)
            assert opt in text, (path, opt)
    assert "PGW_MASK_BOX=%s" in gw and "mask-box-pairing" in gw and "mask-box-pairing" in box


def test_readme_is_short_first_and_says_it_was_not_launched() -> None:
    text = (DIR / "README.md").read_text(encoding="utf-8")
    head, sep, ref = text.partition("\n## Reference")
    assert sep and "has not been launched" in head
    steps = re.findall(r"^\d\. ", head, re.M)
    assert steps == ["1. ", "2. ", "3. "] and "quickcreate?templateURL=" in head
    assert len(head.splitlines()) <= 40
    for word in ("placement group", "PrivateLink", "peering"):
        assert word not in head  # advanced material stays in the reference
    for word in ("PrivateLink", "VPC peering", "NAT gateway", "10 MB per token", "to verify", "ApiKeySecretName",
                 "MaskWorkers"):
        assert word in ref, word
    for name in yaml.load(TEMPLATE.read_text(encoding="utf-8"), Loader=_Cfn)["Parameters"]:  # noqa: S506
        assert f"`{name}`" in ref, name


def test_cfn_lint_when_installed() -> None:
    exe = shutil.which("cfn-lint")
    if exe is None:
        pytest.skip("cfn-lint is not installed (pip install cfn-lint)")
    r = subprocess.run([exe, str(TEMPLATE)], capture_output=True, text=True, check=False, timeout=300)  # noqa: S603
    assert r.returncode == 0, r.stdout + r.stderr
