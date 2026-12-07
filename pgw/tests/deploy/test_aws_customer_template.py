"""Static checks of the customer-side AWS template, version 2 (deploy/aws/customer): no cloud calls, no credentials.

The template has not been launched for real. These tests keep it parseable and keep the contract its README
states: one required secret input (the API key, NoEcho, stored in Secrets Manager, never in user data, tags or
outputs), nothing admitted from the internet, an Auto Scaling group with a list of instance types behind an internal
load balancer with a health check, a role that reads only its own secrets and writes only its own logs, no role for
the vendor, and one bootstrap script (``bootstrap.sh``) that the template carries verbatim and that is run here
with every system command replaced by a stub. ``cfn-lint`` runs when it is installed (1.61.0 passed when this was
written).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest
import yaml
from click.testing import CliRunner

PGW = Path(__file__).resolve().parents[2]
DIR = PGW / "deploy" / "aws" / "customer"
TEMPLATE = DIR / "pgw-customer.yaml"
BOOTSTRAP = DIR / "bootstrap.sh"  # stage 1: what user data carries (fetch, check and install the release)
STAGE2 = PGW / "src" / "pgw" / "sdk" / "endpoint_bootstrap.sh"  # stage 2: inside the release (everything else)
#: EC2's limit on user data, before base64
USER_DATA_LIMIT = 16384
DOC = PGW / "docs" / "sdk" / "managed-endpoint.md"
PSEUDO = {"AWS::Region", "AWS::StackName", "AWS::AccountId", "AWS::Partition", "AWS::StackId", "AWS::NoValue"}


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


def _walk(x: Any) -> Any:
    """Every dict and list below ``x``, depth first."""
    yield x
    if isinstance(x, dict):
        for v in x.values():
            yield from _walk(v)
    elif isinstance(x, list):
        for v in x:
            yield from _walk(v)


def _refs(x: Any) -> set[str]:
    """Names referenced below ``x`` by Ref, GetAtt and ``${Name}`` in Fn::Sub strings."""
    out: set[str] = set()
    for n in _walk(x):
        if not isinstance(n, dict):
            continue
        if "Ref" in n:
            out.add(n["Ref"])
        if "Fn::GetAtt" in n:
            att = n["Fn::GetAtt"]
            out.add(att.split(".")[0] if isinstance(att, str) else att[0])
        if "Fn::Sub" in n:
            sub = n["Fn::Sub"]
            text, local = (sub, {}) if isinstance(sub, str) else (sub[0], sub[1])
            out |= {r.split(".")[0] for r in re.findall(r"\$\{([A-Za-z][A-Za-z0-9:.]*)\}", text)} - set(local)
    return out


def _user_data_parts(tpl: dict[str, Any]) -> list[Any]:
    data = tpl["Resources"]["ServerTemplate"]["Properties"]["LaunchTemplateData"]
    sep, parts = data["UserData"]["Fn::Base64"]["Fn::Join"]
    assert sep == ""
    return list(parts)

NOVALUE = {"Ref": "AWS::NoValue"}



def test_template_parses_and_every_reference_resolves(tpl: dict[str, Any]) -> None:
    assert tpl["AWSTemplateFormatVersion"] == "2010-09-09"
    assert {"Parameters", "Rules", "Resources", "Outputs", "Mappings", "Conditions", "Metadata"} <= set(tpl)
    assert "NOT BEEN LAUNCHED YET" in tpl["Description"] and "no role" in tpl["Description"]
    types = {k: v["Type"] for k, v in tpl["Resources"].items()}
    assert types["EndpointGroup"] == "AWS::AutoScaling::AutoScalingGroup"
    assert types["LoadBalancer"] == "AWS::ElasticLoadBalancingV2::LoadBalancer"
    assert types["ApiKeySecret"] == types["EndpointToken"] == "AWS::SecretsManager::Secret"
    assert "AWS::EC2::Instance" not in types.values()  # servers exist only through the group
    names = set(tpl["Parameters"]) | set(tpl["Resources"]) | PSEUDO
    assert _refs(tpl["Resources"]) | _refs(tpl["Outputs"]) | _refs(tpl["Rules"]) <= names
    conditions = set(tpl["Conditions"])
    for n in _walk([tpl["Resources"], tpl["Outputs"], tpl["Conditions"]]):
        if isinstance(n, dict):
            if "Fn::If" in n:
                assert n["Fn::If"][0] in conditions, n
            if isinstance(n.get("Condition"), str):
                assert n["Condition"] in conditions, n
    assert set(tpl["Outputs"]) == {"EndpointUrl", "ChatUrl", "Connect", "TryIt", "TryItPython", "AccessTokenSecret",
                                   "AccessTokenConsole", "ClientSecurityGroup", "Encryption", "Access", "AccessLogBucket",
                                   "OriginSecret", "Logs", "Servers", "Model"}
    assert set(tpl["Parameters"]) == {
        "ApiKey", "ServiceZoneId", "Model", "ProviderCidr", "ProviderPortFrom", "ProviderPortTo", "PackageVersion",
        "PackageUrl", "PackageSha256", "PackageSigner", "ProviderServiceName", "ProviderPrivateDns", "VpcId", "SubnetId",
        "NewSubnetCidr", "NewVpcCidr", "PublicIp", "Access", "AllowedCidr", "CertificateArn", "DomainName",
        "HostedZoneId", "InternetFacing", "AllowUnencryptedTest", "WebAclArn", "AccessLogs", "CloudFrontPrefixListId",
        "OriginSecretSerial", "Servers", "MaxServers", "UpdatePolicy", "UpdateSchedule", "DrainSeconds", "RequireToken",
        "AccessTokenSecretArn", "EnableSessionManager", "EndpointPort", "LogRetentionDays", "ImageId",
        "MaskStoreGB", "AccessToken", "PlatformUrl", "ListOnPlatform", "ConversationReuse"}
    assert "PlacementGroup" not in TEMPLATE.read_text(encoding="utf-8")  # nothing may depend on one


def test_one_required_secret_input_everything_else_defaulted(tpl: dict[str, Any]) -> None:
    params = tpl["Parameters"]
    groups = tpl["Metadata"]["AWS::CloudFormation::Interface"]["ParameterGroups"]
    assert groups[0]["Parameters"] == ["ApiKey", "AccessToken"]  # the second one is optional
    grouped = [p for g in groups for p in g["Parameters"]]
    assert sorted(grouped) == sorted(params) and len(grouped) == len(set(grouped))
    # the API key, and the service's zone ID that the launch link fills in: nothing else is without a default
    assert {k for k, v in params.items() if "Default" not in v} == {"ApiKey", "ServiceZoneId"}
    assert [k for k, v in params.items() if v.get("NoEcho")] == ["ApiKey", "AccessToken"]
    for v in params.values():
        assert v.get("Description")
    assert re.fullmatch(params["ServiceZoneId"]["AllowedPattern"], "use2-az2")
    assert not re.fullmatch(params["ServiceZoneId"]["AllowedPattern"], "us-east-2b")  # a zone name is refused
    assert params["UpdatePolicy"]["AllowedValues"] == ["approve", "automatic"]
    assert params["UpdatePolicy"]["Default"] == "approve"
    assert params["EnableSessionManager"]["Default"] == "no" and params["PublicIp"]["Default"] == "auto"
    assert params["Servers"]["Default"] == 1 and params["MaxServers"]["Default"] == 2
    # values that end up in the server's settings file are single-quoted there: no pattern may admit a quote
    for name in ("Model", "PackageVersion", "PackageUrl", "PackageSha256", "PackageSigner", "ServiceZoneId",
                 "AccessTokenSecretArn", "PlatformUrl", "ListOnPlatform", "ConversationReuse", "AccessToken"):
        p = params[name]
        assert "AllowedValues" in p or not re.fullmatch(p["AllowedPattern"], "a'b"), name
    url = params["PackageUrl"]["AllowedPattern"]
    assert re.fullmatch(url, "") and re.fullmatch(url, "https://b.s3.us-east-2.amazonaws.com/pgw_sdk-0.1.0-cp312-abi3-linux_x86_64.whl"
                                                  "?X-Amz-Credential=A%2F20261201&X-Amz-Signature=ab12")
    assert not re.fullmatch(url, "http://example.com/a.whl") and not re.fullmatch(url, "https://example.com/a.whl'; x")
    rules = tpl["Rules"]
    assert set(rules) == {"OwnVpcNeedsOneSubnetChoice", "NewVpcTakesNoSubnet", "PackageUrlNeedsItsHash",
                          "InternetFacingNeedsAnAllowList", "InternetFacingNeedsACertificate",
                          "UnencryptedTestIsForInternetFacingOnly", "DomainNameNeedsACertificate",
                          "HostedZoneNeedsADomainName", "OwnTokenNeedsRequireToken", "PackageSignerNeedsPackageUrl",
                          "OwnTokenIsOneOfTheTwo",
                          "PublicAccessIsItsOwnChoice", "FrontDoorOptionsNeedPublicAccess"}
    signer = params["PackageSigner"]["AllowedPattern"]  # a full fingerprint or nothing: never a short key id
    assert re.fullmatch(signer, "") and re.fullmatch(signer, "AB12" * 10) and not re.fullmatch(signer, "AB12CD34")


def test_model_table_sets_servers_and_disk(tpl: dict[str, Any]) -> None:
    models = tpl["Mappings"]["Models"]
    assert set(models) == set(tpl["Parameters"]["Model"]["AllowedValues"])
    assert models["default"] == models["qwen2.5-7b-instruct"]  # the service's default model is the 7B
    for name, row in models.items():
        kinds = [row[f"T{i}"] for i in range(1, 6)]
        assert kinds[0] == "c8i.8xlarge" and len(set(kinds)) == 5, name  # the measured type first, then fallbacks
        for k in kinds:  # 32 vCPUs, Intel with AMX (generation 7 or newer)
            assert re.fullmatch(r"[cmr][78]i\.8xlarge", k), k
        assert row["DiskGiB"] >= 100 and 125 <= row["DiskMbps"] <= 1000 and row["Grace"] >= 1800
        assert row["Preview"] == ("" if name in ("default", "qwen2.5-7b-instruct") else name)
    group = tpl["Resources"]["EndpointGroup"]["Properties"]
    mixed = group["MixedInstancesPolicy"]
    assert [o["InstanceType"]["Fn::FindInMap"][2] for o in mixed["LaunchTemplate"]["Overrides"]] == [
        "T1", "T2", "T3", "T4", "T5"]
    dist = mixed["InstancesDistribution"]
    assert dist["OnDemandAllocationStrategy"] == "prioritized" and dist["OnDemandPercentageAboveBaseCapacity"] == 100
    data = tpl["Resources"]["ServerTemplate"]["Properties"]["LaunchTemplateData"]
    assert "InstanceType" not in data and "KeyName" not in data  # the type comes from the list; no SSH key pair
    ebs = data["BlockDeviceMappings"][0]["Ebs"]
    assert ebs["Encrypted"] is True and ebs["VolumeType"] == "gp3"
    assert ebs["Throughput"]["Fn::FindInMap"][2] == "DiskMbps"
    cond, by_model, by_hand = ebs["VolumeSize"]["Fn::If"]  # the disk follows the mask stock: the model's, or by hand
    assert cond == "AutoStore" and tpl["Conditions"]["AutoStore"] == {"Fn::Equals": [{"Ref": "MaskStoreGB"}, "auto"]}
    assert by_model["Fn::FindInMap"] == ["Models", {"Ref": "Model"}, "DiskGiB"]
    assert by_hand["Fn::FindInMap"] == ["StoreDisk", {"Ref": "MaskStoreGB"}, "DiskGiB"]
    assert data["MetadataOptions"] == {"HttpTokens": "required", "HttpEndpoint": "enabled", "HttpPutResponseHopLimit": 1}


def _disk_rule(store_gb: float) -> int:
    """The template's rule: the stock may fill 90 % of the free disk, 60 GB are for the system, the environment and
    the model's public data; in GiB, rounded up to 10, never under 100."""
    gib = (store_gb / 0.9 + 60.0) * 1e9 / 2**30
    return max(100, int(-(-gib // 10) * 10))


def test_the_disk_holds_a_mask_stock_for_one_request_of_the_whole_context(tpl: dict[str, Any]) -> None:
    """``MaskStoreGB=auto``: what ``pgw.sdk.sizing.on_disk_target`` asks for (one request of the model's context, at
    most 320 GB) fits each model's volume by the sizing code's own disk rule, with the model's data beside it."""
    from pgw.sdk import sizing

    assert sizing.ON_DISK_MAX_GB == 320.0 and sizing.ON_DISK_DISK_SHARE == 0.9
    models = tpl["Mappings"]["Models"]
    # bytes of one slot (pgw.sdk.sizing, tests/sdk/test_sizing.py), tokens of context, GB of public data in the cache
    facts = {"qwen2.5-7b-instruct": (6_170_624, 32768, 13.0), "qwen2.5-14b-instruct": (9_259_008, 32768, 30.0),
             "qwen2.5-32b-instruct": (19_220_480, 32768, 45.0)}
    want = {"qwen2.5-7b-instruct": (32768, 270), "qwen2.5-14b-instruct": (32768, 370),
            "qwen2.5-32b-instruct": (16648, 390)}
    for name, (slot, ctx, cache_gb) in facts.items():
        target, why = sizing.on_disk_target(slot, ctx)
        disk = models[name]["DiskGiB"]
        assert (target, disk) == want[name], (name, target, disk, why)
        assert disk == _disk_rule(target * slot / 1e9), name
        free = disk * 2**30 - (cache_gb + 12.0) * 1e9  # 12 GB: the system and the Python environment
        fit = sizing.stock_fit(slot, disk_free_bytes=int(free), disk_share=sizing.ON_DISK_DISK_SHARE)
        got, limited = sizing.on_disk_target(slot, ctx, disk=fit)
        assert got == target and "limited by" not in limited, (name, got, limited)
        assert (target + 128) * slot <= sizing.ON_DISK_DISK_SHARE * free, name  # one segment above the target too
    assert models["default"]["DiskGiB"] == models["qwen2.5-7b-instruct"]["DiskGiB"]
    # by hand: the same rule for every value on offer; 640 GB is the 32B's whole context
    p = tpl["Parameters"]["MaskStoreGB"]
    assert p["Default"] == "auto" and p["AllowedValues"][0] == "auto"
    table = tpl["Mappings"]["StoreDisk"]
    assert set(table) == set(p["AllowedValues"])
    for gb in p["AllowedValues"][1:]:
        assert table[gb]["DiskGiB"] == _disk_rule(float(gb)), gb
    assert 640e9 // 19_220_480 >= 32768 and "640" in p["Description"] and "320 GB" in p["Description"]
    conf = next(x for x in _user_data_parts(tpl) if isinstance(x, dict))["Fn::Sub"][0]
    assert "PGW_MASK_STORE_GB='${MaskStoreGB}'" in conf


def test_the_server_keeps_its_stock_on_disk_and_starts_with_what_is_there(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Stage 2 writes the mask stock's settings where ``pgw setup`` and the service both read them: on disk,
    ``overcommit``, and a budget only when the stack names one. They parse to the SDK options meant."""
    text = STAGE2.read_text(encoding="utf-8")
    env = text.split("cat > /etc/pgw/endpoint.env <<ENV\n")[1].split("\nENV\n")[0].splitlines()
    assert "PGW_MASK_STORE_ON_DISK=1" in env and "PGW_MASK_ADMISSION=overcommit" in env
    assert "${STORE_GB:+PGW_MASK_STORE_GB=$STORE_GB}" in env
    assert "EnvironmentFile=/etc/pgw/endpoint.env" in text and "/etc/pgw/endpoint.env | xargs" in text
    if shutil.which("bash") is None or not Path("/usr/bin/install").exists():
        return
    from pgw.sdk.options import SDKOptions

    base = {"PGW_KEY_SOURCE": "secretsmanager:k", "PGW_PREINSTALLED": "1", "PGW_REGION": "us-east-2"}
    for given, budget in (({}, None), ({"PGW_MASK_STORE_GB": "auto"}, None), ({"PGW_MASK_STORE_GB": "128"}, "128"),
                          ({"PGW_MASK_STORE_GB": "12; rm"}, None)):
        rc, out, _calls, root = _stub_run(tmp_path / f"s{len(given)}{budget}{len(str(given))}", {**base, **given},
                                          preinstalled=True)
        assert rc == 0, out
        lines = [ln for ln in (root / "etc/pgw/endpoint.env").read_text().splitlines() if "=" in ln]
        settings = dict(ln.split("=", 1) for ln in lines)
        assert settings["PGW_MASK_STORE_ON_DISK"] == "1" and settings["PGW_MASK_ADMISSION"] == "overcommit"
        assert settings.get("PGW_MASK_STORE_GB") == budget, (given, settings)
        assert ("is not a number" in out) is ("rm" in str(given))
        monkeypatch.delenv("PGW_MASK_STORE_GB", raising=False)
        for k, v in settings.items():
            if k.startswith("PGW_MASK_"):
                monkeypatch.setenv(k, v)
        opts = SDKOptions.from_env()
        assert opts.mask_store_on_disk is True and opts.mask_admission == "overcommit"
        assert opts.mask_store_gb == (float(budget) if budget else SDKOptions.mask_store_gb)


def test_the_api_key_goes_into_the_secret_and_nowhere_else(tpl: dict[str, Any]) -> None:
    text = TEMPLATE.read_text(encoding="utf-8")
    assert not re.search(r"pgw_(live|test)_[A-Za-z0-9]", text)
    res = tpl["Resources"]
    users = [name for name, r in res.items() if "ApiKey" in _refs(r)]
    assert users == ["ApiKeySecret"] and res["ApiKeySecret"]["Properties"]["SecretString"] == {"Ref": "ApiKey"}
    assert "ApiKey" not in _refs(tpl["Outputs"]) and "ApiKey" not in _refs(tpl["Conditions"])
    for r in res.values():  # no tag carries it either (tags are plain text to anyone who can describe a resource)
        assert "ApiKey" not in _refs(r.get("Properties", {}).get("Tags", []))
    parts = _user_data_parts(tpl)
    assert "ApiKey" not in _refs(parts) and "EndpointToken" not in {r for p in parts[:4] for r in _refs(p)}
    conf = next(p for p in parts if isinstance(p, dict))["Fn::Sub"]
    assert "PGW_KEY_SOURCE='secretsmanager:${ApiKeySecret}'" in conf[0]  # the secret's ARN, not its value
    # the token: the one the stack makes, or the customer's own secret, named by its ARN either way
    assert conf[1]["TokenSource"]["Fn::If"] == ["WithToken", {"Fn::If": [
        "MakeToken", {"Fn::Sub": "secretsmanager:${EndpointToken}"},
        {"Fn::Sub": "secretsmanager:${AccessTokenSecretArn}"}]}, ""]
    assert "GenerateSecretString" in res["EndpointToken"]["Properties"] and res["EndpointToken"]["Condition"] == "MakeToken"
    # a token the customer enters (made in their browser by the platform's page, or their own) goes into that same
    # secret and nowhere else; with the field empty the stack makes one as before
    made = {"PasswordLength": 43, "ExcludePunctuation": True}
    assert res["EndpointToken"]["Properties"]["SecretString"] == {"Fn::If": ["GivenToken", {"Ref": "AccessToken"}, NOVALUE]}
    assert res["EndpointToken"]["Properties"]["GenerateSecretString"] == {"Fn::If": ["GivenToken", NOVALUE, made]}
    assert tpl["Conditions"]["GivenToken"] == {"Fn::Not": [{"Fn::Equals": [{"Ref": "AccessToken"}, ""]}]}
    assert [name for name, r in res.items() if "AccessToken" in _refs(r)] == ["EndpointToken"]
    assert "AccessToken" not in _refs(tpl["Outputs"]) and "AccessToken" not in _refs(parts)
    pat = tpl["Parameters"]["AccessToken"]["AllowedPattern"]
    assert re.fullmatch(pat, "") and re.fullmatch(pat, "A" * 43) and re.fullmatch(pat, "a-b_" * 20)
    assert not re.fullmatch(pat, "A" * 42) and not re.fullmatch(pat, "A" * 42 + "'") and not re.fullmatch(pat, "A" * 129)
    assert tpl["Conditions"]["MakeToken"] == {"Fn::And": [{"Condition": "WithToken"},
                                                         {"Fn::Equals": [{"Ref": "AccessTokenSecretArn"}, ""]}]}
    # the outputs name secrets, they never resolve one; the one resolved secret of the template is the origin
    # secret, in the header CloudFront adds (never the API key or the access token)
    assert "{{resolve:" not in text.split("\nOutputs:")[1]
    assert text.count("{{resolve:") == 1 and "{{resolve:secretsmanager:${OriginSecret}:SecretString}}" in text
    try_it = json.dumps(tpl["Outputs"]["TryIt"])
    assert "aws secretsmanager get-secret-value" in try_it and "ApiKeySecret" not in try_it


def test_user_data_is_settings_plus_the_bootstrap_script_verbatim(tpl: dict[str, Any]) -> None:
    parts = _user_data_parts(tpl)
    script = BOOTSTRAP.read_text(encoding="utf-8")
    assert parts[0] == "#!/bin/bash\n" and parts[-1] == script, "run: python deploy/aws/customer/embed_bootstrap.py"
    r = subprocess.run([sys.executable, str(DIR / "embed_bootstrap.py"), "--check"], check=False)  # noqa: S603
    assert r.returncode == 0
    conf = next(p for p in parts if isinstance(p, dict))["Fn::Sub"][0]
    names = re.findall(r"^(PGW_[A-Z0-9_]+)=", conf, re.M)
    both = script + STAGE2.read_text(encoding="utf-8")
    for name in names:  # every setting the template writes is one a stage of the bootstrap reads
        assert f"{name}" in both, name
    assert "PGW_CFN_RESOURCE='EndpointGroup'" in conf and conf.rstrip().endswith("CONF")
    # EC2 user data is limited to 16 KB before base64. The settings grow by the parameter values (three ARNs, a
    # URL: 2500 bytes is generous), and beyond that at least 4 KB must stay free: user data carries only stage 1,
    # which fetches and checks the release; what a server does after that is in the release (stage 2) and does not
    # count here. A line added to stage 1 must not be what breaks every launch.
    size = sum(len(p.encode()) if isinstance(p, str) else len(conf.encode()) for p in parts)
    assert size + 2500 + 4096 <= USER_DATA_LIMIT, f"user data is {size} bytes: under 4 KB of headroom"
    # stage 1 ends by handing over to the bootstrap inside the release it has just checked, and does nothing after
    assert script.rstrip().endswith("exec /opt/pgw/bin/python -m pgw.sdk.endpoint_bootstrap")
    assert script.index("sha256sum -c") < script.index("/pip install") < script.index("\n/opt/pgw/bin/python -c")
    code = "\n".join(ln for ln in script.splitlines() if not ln.lstrip().startswith("#"))
    for stage2_only in ("pgw setup", "pgw sdk serve", "systemctl", "pgw-fetch-key", "cloudwatch", "hold-idle"):
        assert stage2_only not in code, stage2_only


def test_stage_2_is_the_script_inside_the_client_package(monkeypatch: pytest.MonkeyPatch) -> None:
    """``python -m pgw.sdk.endpoint_bootstrap`` runs the file that ships in the wheel (so the release's checksum and
    signature cover it), with bash and nothing in between."""
    import tomllib

    from pgw.sdk import endpoint_bootstrap as eb

    assert eb.SCRIPT == STAGE2 and STAGE2.is_file()
    data = tomllib.loads((PGW / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["setuptools"]["package-data"]
    assert "sdk/endpoint_bootstrap.sh" in data["pgw"]
    ran: list[Any] = []
    monkeypatch.setattr(eb.os, "execv", lambda path, argv: ran.append((path, argv)))
    eb.main([])
    assert ran and ran[0][0].endswith("bash") and ran[0][1][1:] == [str(STAGE2)]
    assert eb.main(["--unknown"]) == 2 and len(ran) == 1
    if shutil.which("bash") is None or Path("/etc/pgw/endpoint.conf").exists():
        return
    # the real thing, as stage 1 starts it, stopped by its first line of work: no settings, nothing is touched
    env = {k: v for k, v in os.environ.items() if not k.startswith("PGW_")}
    r = subprocess.run([sys.executable, "-m", "pgw.sdk.endpoint_bootstrap"], capture_output=True, text=True,
                       env={**env, "PYTHONPATH": str(PGW / "src")}, check=False, timeout=120)
    assert r.returncode != 0 and "PGW_KEY_SOURCE is required" in r.stderr, r.stderr[-500:]


def test_nothing_is_admitted_from_the_internet(tpl: dict[str, Any]) -> None:
    res = tpl["Resources"]
    ingress: list[dict[str, Any]] = []
    for r in res.values():
        if r["Type"] == "AWS::EC2::SecurityGroupIngress":
            ingress.append(r["Properties"])
        if r["Type"] == "AWS::EC2::SecurityGroup":
            ingress += [n for n in _walk(r["Properties"].get("SecurityGroupIngress", [])) if isinstance(n, dict)
                        and "IpProtocol" in n]
    assert len(ingress) >= 15
    for rule in ingress:
        assert rule.get("CidrIp") != "0.0.0.0/0" and "CidrIpv6" not in rule, rule
        assert sum(k in rule for k in ("CidrIp", "SourceSecurityGroupId", "SourcePrefixListId")) == 1, rule
        assert rule["IpProtocol"] == "tcp" and 22 not in (rule["FromPort"], rule["ToPort"]), rule
    # the servers take connections from the load balancer only, on the endpoint's port
    assert "SecurityGroupIngress" not in res["ServerSecurityGroup"]["Properties"]
    server_in = [r["Properties"] for r in res.values() if r["Type"] == "AWS::EC2::SecurityGroupIngress"
                 and r["Properties"]["GroupId"] == {"Ref": "ServerSecurityGroup"}]
    assert len(server_in) == 1 and server_in[0]["SourceSecurityGroupId"] == {"Ref": "LoadBalancerSecurityGroup"}
    via_cloudfront = res["LoadBalancerSecurityGroup"]["Properties"]["SecurityGroupIngress"]["Fn::If"]
    assert via_cloudfront[0] == "ViaCloudFront"  # Access public has its own test below
    lb_in = via_cloudfront[2]["Fn::If"]
    assert [r["CidrIp"] for r in lb_in[1][:3]] == ["10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"]
    assert lb_in[2][0]["CidrIp"] == {"Fn::Select": [0, {"Fn::Split": [",", {"Ref": "AllowedCidr"}]}]}
    for branch in lb_in[1:]:  # besides the ranges: members of the client group, which itself opens nothing
        assert branch[-1]["SourceSecurityGroupId"] == {"Ref": "ClientSecurityGroup"} and len(branch) in (2, 4)
    clients = res["ClientSecurityGroup"]["Properties"]
    assert "SecurityGroupIngress" not in clients and clients["SecurityGroupEgress"] == [
        {"IpProtocol": "tcp", "FromPort": 1, "ToPort": 1, "CidrIp": "127.0.0.1/32", "Description": "nothing"}]
    assert res["LoadBalancerSecurityGroup"]["Properties"]["SecurityGroupEgress"][0]["DestinationSecurityGroupId"] == {
        "Ref": "ServerSecurityGroup"}
    egress = res["ServerSecurityGroup"]["Properties"]["SecurityGroupEgress"]
    assert len(egress) == 2 and egress[0]["CidrIp"] == {"Ref": "ProviderCidr"}
    assert (egress[0]["FromPort"], egress[0]["ToPort"]) == ({"Ref": "ProviderPortFrom"}, {"Ref": "ProviderPortTo"})
    assert egress[1]["FromPort"] == egress[1]["ToPort"] == 443
    lb = res["LoadBalancer"]["Properties"]
    assert lb["Scheme"] == {"Fn::If": ["Public", "internet-facing", "internal"]} and lb["Type"] == "network"
    # internal unless asked for, and then only with an allow-list (no range of which can be the internet)
    assert tpl["Parameters"]["InternetFacing"]["Default"] == "no"
    assert tpl["Conditions"]["Public"] == {"Fn::Equals": [{"Ref": "InternetFacing"}, "yes"]}
    rule = tpl["Rules"]["InternetFacingNeedsAnAllowList"]
    assert rule["RuleCondition"] == {"Fn::Equals": [{"Ref": "InternetFacing"}, "yes"]}
    assert {"Fn::Not": [{"Fn::Equals": [{"Ref": "AllowedCidr"}, ""]}]} in [a["Assert"] for a in rule["Assertions"]]
    assert not re.fullmatch(tpl["Parameters"]["AllowedCidr"]["AllowedPattern"], "0.0.0.0/0")
    assert lb["SecurityGroups"] == [{"Ref": "LoadBalancerSecurityGroup"}]
    # a public address is for outbound connections only and never the default in the customer's own subnet
    nic = res["ServerTemplate"]["Properties"]["LaunchTemplateData"]["NetworkInterfaces"][0]
    assert nic["AssociatePublicIpAddress"] == {"Fn::If": ["WithPublicIp", True, False]}
    cond = tpl["Conditions"]["WithPublicIp"]["Fn::Or"]
    assert cond[1] == {"Fn::And": [{"Fn::Equals": [{"Ref": "PublicIp"}, "auto"]}, {"Condition": "CreateVpc"}]}
    assert res["Subnet"]["Properties"]["MapPublicIpOnLaunch"] is False


def test_placement_by_zone_id_with_or_without_the_customers_vpc(tpl: dict[str, Any]) -> None:
    res = tpl["Resources"]
    subnet = res["Subnet"]
    assert subnet["Condition"] == "CreateSubnet"
    assert subnet["Properties"]["AvailabilityZoneId"] == {"Ref": "ServiceZoneId"}
    assert "AvailabilityZone" not in subnet["Properties"]  # zone names differ per account
    for name in ("Vpc", "InternetGateway", "InternetGatewayAttachment", "RouteTable", "DefaultRoute", "SubnetRoutes"):
        assert res[name]["Condition"] == "CreateVpc", name
    use = {"Fn::If": ["CreateSubnet", {"Ref": "Subnet"}, {"Ref": "SubnetId"}]}
    assert res["EndpointGroup"]["Properties"]["VPCZoneIdentifier"] == [use]  # one subnet: the service's zone
    assert res["LoadBalancer"]["Properties"]["Subnets"] == [use]
    for name in ("ProviderEndpoint", "ProviderEndpointSecurityGroup", "ServerToProviderEndpoint"):
        assert res[name]["Condition"] == "WithPrivateLink", name  # the PrivateLink design: off unless asked for
    assert tpl["Parameters"]["ProviderServiceName"]["Default"] == ""
    assert "DESIGN ONLY" in tpl["Parameters"]["ProviderServiceName"]["Description"]


def test_self_healing_and_updates(tpl: dict[str, Any]) -> None:
    res = tpl["Resources"]
    group = res["EndpointGroup"]
    props = group["Properties"]
    assert props["MinSize"] == "1" and props["MaxSize"] == {"Ref": "MaxServers"}
    assert props["DesiredCapacity"] == {"Ref": "Servers"}
    assert props["HealthCheckType"] == "ELB" and props["TargetGroupARNs"] == [{"Ref": "TargetGroup"}]
    assert props["HealthCheckGracePeriod"]["Fn::FindInMap"][2] == "Grace"
    tg = res["TargetGroup"]["Properties"]
    assert tg["HealthCheckProtocol"] == "HTTP" and tg["HealthCheckPath"] == "/healthz" and tg["Protocol"] == "TCP"
    assert tg["HealthCheckIntervalSeconds"] * tg["UnhealthyThresholdCount"] >= 120  # slow to call a busy server dead
    drain = {a["Key"]: a["Value"] for a in tg["TargetGroupAttributes"]}
    assert drain["deregistration_delay.timeout_seconds"] == {"Ref": "DrainSeconds"}
    assert res["Listener"]["Properties"]["DefaultActions"][0]["TargetGroupArn"] == {"Ref": "TargetGroup"}
    # the stack is complete only when the endpoint answers; an update starts the new server before the old one stops
    assert group["CreationPolicy"]["ResourceSignal"]["Count"] == {"Ref": "Servers"}
    roll = group["UpdatePolicy"]["AutoScalingRollingUpdate"]
    assert roll["WaitOnResourceSignals"] is True and roll["MaxBatchSize"] == 1
    assert roll["MinInstancesInService"] == {"Fn::If": ["SingleMax", 0, 1]}
    lt = props["MixedInstancesPolicy"]["LaunchTemplate"]["LaunchTemplateSpecification"]
    assert lt["Version"] == {"Fn::GetAtt": "ServerTemplate.LatestVersionNumber"}  # a new release is a new version
    # UpdatePolicy automatic: a schedule that may start a refresh of this one group and nothing else
    assert res["RefreshSchedule"]["Condition"] == res["RefreshRole"]["Condition"] == "AutomaticUpdates"
    stmt = res["RefreshRole"]["Properties"]["Policies"][0]["PolicyDocument"]["Statement"]
    assert len(stmt) == 1 and stmt[0]["Action"] == "autoscaling:StartInstanceRefresh"
    assert "${EndpointGroup}" in stmt[0]["Resource"]["Fn::Sub"]
    target = res["RefreshSchedule"]["Properties"]["Target"]
    assert target["Arn"].endswith("aws-sdk:autoscaling:startInstanceRefresh")
    for branch in target["Input"]["Fn::If"][1:]:
        body = json.loads(branch["Fn::Sub"].replace("${EndpointGroup}", "g"))
        assert body["AutoScalingGroupName"] == "g" and "MinHealthyPercentage" in body["Preferences"]
    assert tpl["Parameters"]["ImageId"]["Default"].startswith("resolve:ssm:")  # a fresh server gets the newest image


def test_least_privilege_and_no_role_for_the_vendor(tpl: dict[str, Any]) -> None:
    res = tpl["Resources"]
    roles = {k: v for k, v in res.items() if v["Type"] == "AWS::IAM::Role"}
    assert set(roles) == {"ServerRole", "RefreshRole"}
    for name, role in roles.items():  # only AWS services of this account assume a role: no account, no vendor
        for st in role["Properties"]["AssumeRolePolicyDocument"]["Statement"]:
            assert set(st["Principal"]) == {"Service"}, name
            assert st["Principal"]["Service"] in ("ec2.amazonaws.com", "scheduler.amazonaws.com")
    text = TEMPLATE.read_text(encoding="utf-8")
    assert not re.search(r"arn:aws[a-z-]*:iam::\d{12}:", text) and "sts:ExternalId" not in text
    role = res["ServerRole"]["Properties"]
    managed = role["ManagedPolicyArns"]["Fn::If"]
    assert managed[0] == "WithSessionManager" and managed[2] == {"Ref": "AWS::NoValue"}  # no shell by default
    assert "AmazonSSMManagedInstanceCore" in managed[1][0]["Fn::Sub"]
    stmts = {s["Sid"]: s for s in role["Policies"][0]["PolicyDocument"]["Statement"]}
    assert set(stmts) == {"ReadOwnSecrets", "WriteOwnLogs", "WriteOwnMetrics"}
    secrets = stmts["ReadOwnSecrets"]
    assert secrets["Action"] == "secretsmanager:GetSecretValue"
    assert secrets["Resource"] == [{"Ref": "ApiKeySecret"}, {"Fn::If": ["WithToken", {"Fn::If": [
        "MakeToken", {"Ref": "EndpointToken"}, {"Fn::Sub": "${AccessTokenSecretArn}"}]}, {"Ref": "AWS::NoValue"}]},
        {"Fn::If": ["ViaCloudFront", {"Ref": "OriginSecret"}, {"Ref": "AWS::NoValue"}]}]
    assert stmts["WriteOwnLogs"]["Resource"] == {"Fn::GetAtt": "LogGroup.Arn"}
    assert all(a.startswith("logs:") and "Delete" not in a and "CreateLogGroup" not in a
               for a in stmts["WriteOwnLogs"]["Action"])
    metrics = stmts["WriteOwnMetrics"]
    assert metrics["Action"] == "cloudwatch:PutMetricData"
    assert metrics["Condition"]["StringEquals"]["cloudwatch:namespace"] == {"Fn::Sub": "PGW/${AWS::StackName}"}
    for s in stmts.values():
        if s is not metrics:
            assert s["Resource"] != "*"
    assert res["LogGroup"]["Properties"]["LogGroupName"] == {"Fn::Sub": "/pgw/${AWS::StackName}"}


# ---- the bootstrap script --------------------------------------------------------------------------------------

def test_bootstrap_is_valid_shell_and_uses_commands_that_exist() -> None:
    from pgw.cli import cli

    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash is not installed")
    stage1 = BOOTSTRAP.read_text(encoding="utf-8")
    script = STAGE2.read_text(encoding="utf-8")
    for text in (stage1, script):
        assert text.startswith("#!/bin/bash\n") and "set -Euo pipefail" in text
        assert "set -x" not in text and "xtrace" not in text  # nothing echoes commands
    for name in (BOOTSTRAP, STAGE2, DIR / "runinstances_test.sh"):
        r = subprocess.run([bash, "-n", str(name)], capture_output=True, text=True, check=False)  # noqa: S603
        assert r.returncode == 0, r.stderr
    # the order matters: the root helper first (so the setup finds the idle states held), then setup, then the service
    assert script.index("pgw sdk hold-idle --install") < script.index("pgw setup $MODEL_ARG") < script.index("pgw sdk serve ")
    assert "ExecStartPre=+/usr/local/sbin/pgw-fetch-key" in script and "User=pgw" in script
    assert "RELEASE SIGNATURE HOOK" in stage1 and "sha256sum -c" in stage1
    used = {
        ("setup",): ["--model", "--api-key-file"],
        ("sdk", "serve"): ["--host", "--port", "--model", "--api-key-file", "--token-file", "--origin-secret-file"],
        ("sdk", "hold-idle"): ["--install"],
    }
    runner = CliRunner()
    for path, options in used.items():
        r = runner.invoke(cli, [*path, "--help"])
        assert r.exit_code == 0, r.output
        for opt in options:
            assert opt in r.output and opt in script, (path, opt)
    job = (DIR / "runinstances_test.sh").read_text(encoding="utf-8")
    assert "bash deploy/aws/customer/bootstrap.sh" in job and "PGW_PREINSTALLED=1" in job
    assert 'PGW_KEY_SOURCE="file:$K"' in job  # the key arrives as a file on the server, never as a job variable


_STUBS = {
    "dnf": 'echo "dnf $*" >> "$CALLS"',
    "useradd": 'echo "useradd $*" >> "$CALLS"',
    "id": "exit 1",
    "chown": "exit 0",
    "install": 'a=(); while [ $# -gt 0 ]; do case "$1" in -o|-g) shift;; *) a+=("$1");; esac; shift; done; '
               'exec /usr/bin/install "${a[@]}"',
    "runuser": 'shift 3; echo "runuser $*" >> "$CALLS"; exec "$@"',
    "systemctl": 'echo "systemctl $*" >> "$CALLS"',
    "aws": 'echo "aws $*" >> "$CALLS"; printf "pgw_live_STUBKEYVALUE"',
    "python3.12": 'd="$3"; mkdir -p "$d/bin"; cp "$STUBDIR/pip" "$STUBDIR/pgw" "$STUBDIR/python" "$d/bin/"',
    # the venv's python: stage 1 asks it whether the release has stage 2 (-c), then runs stage 2 (-m)
    "python": 'echo "python $1 ${2:0:28}" >> "$CALLS"; case "$1" in -c) exit "${NO_STAGE2:-0}";; esac; '
              'exec bash "$STAGE2"',
    "pip": 'echo "pip $*" >> "$CALLS"; if [ "$1" = download ]; then touch "$7/pgw_sdk-0.1.0-py3-none-any.whl"; fi',
    "pgw": 'echo "pgw $*" >> "$CALLS"; if [ "$1" = setup ]; then echo "Ready. Expect about 18.2 tokens per second."; fi',
    "curl": 'echo "curl $*" >> "$CALLS"; case "$*" in *api/token*) echo tok;; *availability-zone-id*) echo use2-az1;; '
            '*placement/region*) echo us-east-2;; *.whl*) while [ $# -gt 0 ]; do if [ "$1" = -o ]; then echo wheel > "$2"; fi; '
            'shift; done;; *example.invalid/r/*) while [ $# -gt 1 ]; do if [ "$1" = -o ]; then out="$2"; fi; shift; done; '
            'cp "$RELEASE_DIR/${1##*/}" "$out";; esac',
    "cfn-signal": 'echo "cfn-signal $*" >> "$CALLS"',
    "amazon-cloudwatch-agent-ctl": 'echo "cwagent $*" >> "$CALLS"',
}


def _stub_run(tmp_path: Path, env: dict[str, str], preinstalled: bool = False) -> tuple[int, str, list[str], Path]:
    """Run bootstrap.sh (stage 1, which runs stage 2 as the release's python would) with the absolute paths of
    both moved under ``tmp_path`` and every system command a stub."""
    root = tmp_path / "root"
    stubs = root / "bin"
    for d in ("bin", "etc/systemd/system", "var/log", "var/lib", "usr/local/sbin", "run", "opt/aws/bin",
              "opt/aws/amazon-cloudwatch-agent/bin"):
        (root / d).mkdir(parents=True)
    for src, name in ((BOOTSTRAP, "bootstrap.sh"), (STAGE2, "endpoint_bootstrap.sh")):
        script = src.read_text(encoding="utf-8")
        for path in ("/etc/pgw", "/var/log/pgw", "/usr/local/sbin", "/opt/pgw", "/run/pgw-endpoint",
                     "/etc/systemd/system", "/opt/aws", "/var/lib/pgw", "/etc/logrotate.d"):
            script = script.replace(path, f"{root}{path}")
        (root / name).write_text(script)
    for name, body in _STUBS.items():
        where = {"cfn-signal": root / "opt/aws/bin",
                 "amazon-cloudwatch-agent-ctl": root / "opt/aws/amazon-cloudwatch-agent/bin"}.get(name, stubs)
        f = where / name
        f.write_text(f"#!/bin/bash\n{body}\n")
        f.chmod(f.stat().st_mode | stat.S_IXUSR)
    if preinstalled:
        (root / "opt/pgw/bin").mkdir(parents=True)
        for name in ("pip", "pgw", "python"):
            shutil.copy(stubs / name, root / "opt/pgw/bin" / name)
    calls = root / "calls.txt"
    calls.touch()
    full = {"PATH": f"{stubs}:{os.environ['PATH']}", "CALLS": str(calls), "STUBDIR": str(stubs),
            "STAGE2": str(root / "endpoint_bootstrap.sh"), **env}
    r = subprocess.run(["bash", str(root / "bootstrap.sh")], capture_output=True, text=True, env=full,  # noqa: S603, S607
                       check=False, timeout=120)
    return r.returncode, r.stdout + r.stderr, calls.read_text().splitlines(), root


def _leaks(root: Path, needle: str) -> list[str]:
    out = []
    for f in root.rglob("*"):
        if f.is_file() and needle.encode() in f.read_bytes():
            out.append(str(f.relative_to(root)))
    return sorted(out)


@pytest.mark.skipif(shutil.which("bash") is None or not Path("/usr/bin/install").exists(), reason="needs bash")
def test_bootstrap_stub_run_as_the_template_starts_it(tmp_path: Path) -> None:
    wheel_sha = hashlib.sha256(b"wheel\n").hexdigest()
    rc, out, calls, root = _stub_run(tmp_path, {
        "PGW_KEY_SOURCE": "secretsmanager:arn:aws:secretsmanager:us-east-2:111122223333:secret:s-api-key-ab12",
        "PGW_TOKEN_SOURCE": "secretsmanager:arn:aws:secretsmanager:us-east-2:111122223333:secret:s-access-token-ab12",
        "PGW_MODEL": "qwen2.5-32b-instruct", "PGW_PREVIEW_MODELS": "qwen2.5-32b-instruct",
        "PGW_PACKAGE_URL": "https://example.invalid/pgw_sdk-0.1.0-py3-none-any.whl?X-Amz-Credential=a%2Fb&X-Amz-Signature=c",
        "PGW_PACKAGE_SHA256": wheel_sha, "PGW_SERVICE_ZONE_ID": "use2-az2", "PGW_LOG_GROUP": "/pgw/s",
        "PGW_METRIC_NAMESPACE": "PGW/s", "PGW_CFN_STACK": "s", "PGW_CFN_RESOURCE": "EndpointGroup",
        "PGW_PUBLIC_URL": "https://d111111abcdef8.cloudfront.net", "PGW_PLATFORM_URL": "https://console.example/platform",
        "PGW_LIST_ON_PLATFORM": "yes", "PGW_CONVERSATION_REUSE": "on"})
    assert rc == 0, out
    assert "READY: the endpoint answers on port 8000. Ready. Expect about 18.2 tokens per second." in out
    # where the chat is, what the endpoint is called, the platform's address and conversation reuse reach the service
    env = (root / "etc/pgw/endpoint.env").read_text().splitlines()
    for line in ("PGW_SERVE_PUBLIC_URL=https://d111111abcdef8.cloudfront.net", "PGW_SERVE_NAME=s", "PGW_SERVE_REGISTER=1",
                 "PGW_SERVE_PLATFORM_URL=https://console.example/platform", "PGW_SERVE_PREFIX_CACHE=auto"):
        assert line in env, line
    assert "WARNING: this server is in zone use2-az1, the PGW service is in use2-az2" in out
    # stage 1: Python, the release fetched and checked, installed; then stage 2 from inside it: everything else
    order = [next(i for i, c in enumerate(calls) if c.startswith(p)) for p in (
        "dnf install -y -q python3.12", "curl -fsS --proto =https", "pip install", "python -c ",
        "python -m pgw.sdk.endpoint_bootstrap", "dnf install -y -q ethtool", "cwagent ",
        "aws secretsmanager get-secret-value",
        "pgw sdk hold-idle --install", "pgw setup --model qwen2.5-32b-instruct", "systemctl restart pgw-endpoint",
        "cfn-signal -e 0")]
    assert order == sorted(order), calls
    assert out.count("== PGW endpoint bootstrap, stage") == 2
    log = (root / "var/log/pgw/bootstrap.log").read_text()
    assert log.count("READY: the endpoint answers") == 1  # one log for both stages, each line once
    assert calls[-1] == "cfn-signal -e 0 -r ready --stack s --resource EndpointGroup --region us-east-2"
    unit = (root / "etc/systemd/system/pgw-endpoint.service").read_text()
    assert "User=pgw\n" in unit and "Restart=always" in unit
    for line in ("NoNewPrivileges=yes", "ProtectSystem=full", "PrivateTmp=yes", "ProtectKernelModules=yes",
                 "ProtectControlGroups=yes", "RestrictSUIDSGID=yes", "LockPersonality=yes", "LimitCORE=0"):
        assert f"\n{line}\n" in unit, line  # the service: an unprivileged user, no new privileges, no core dump
    assert unit.count("ExecStartPre=+") == 2 and "--token-file" in unit and "--host 0.0.0.0 --port 8000" in unit
    assert "PGW_SDK_PREVIEW_MODELS=qwen2.5-32b-instruct" in (root / "etc/pgw/endpoint.env").read_text()
    agent = json.loads((root / "etc/pgw/cloudwatch.json").read_text())
    files = agent["logs"]["logs_collected"]["files"]["collect_list"]
    assert {f["log_group_name"] for f in files} == {"/pgw/s"} and agent["metrics"]["namespace"] == "PGW/s"
    assert agent["metrics"]["append_dimensions"] == {"InstanceId": "${aws:InstanceId}"}
    # the key the stub secret store returned is in memory (/run) and nowhere else: no log, unit or settings file
    # (the access token is read by the service's own start, which systemd does: not part of this run)
    assert _leaks(root, "STUBKEYVALUE") == ["bin/aws", "run/pgw-endpoint/api-key"]
    assert stat.S_IMODE((root / "run/pgw-endpoint/api-key").stat().st_mode) == 0o600


@pytest.mark.skipif(shutil.which("bash") is None or not Path("/usr/bin/install").exists(), reason="needs bash")
def test_bootstrap_stub_run_refuses_a_release_that_does_not_match(tmp_path: Path) -> None:
    rc, out, calls, _ = _stub_run(tmp_path, {
        "PGW_KEY_SOURCE": "secretsmanager:x", "PGW_PACKAGE_URL": "https://example.invalid/a.whl",
        "PGW_PACKAGE_SHA256": "0" * 64, "PGW_CFN_STACK": "s", "PGW_CFN_RESOURCE": "EndpointGroup"})
    assert rc == 1 and "does not match PackageSha256: nothing was installed" in out
    assert not any(c.startswith(("pip install", "pgw ", "aws ", "systemctl")) for c in calls), calls
    assert any(c.startswith("cfn-signal -e 1 ") for c in calls)  # the stack fails with the reason
    rc, out, calls, _ = _stub_run(tmp_path / "nohash", {"PGW_KEY_SOURCE": "secretsmanager:x",
                                                        "PGW_PACKAGE_URL": "https://example.invalid/a.whl"})
    assert rc == 1 and "PackageUrl needs PackageSha256" in out and not any(c.startswith("pip") for c in calls)
    assert not any(c.startswith("python -m") for c in calls)  # stage 2 never runs from a release that failed a check
    # a release from before the two stages: the stack fails with a reason that names the cause
    rc, out, calls, _ = _stub_run(tmp_path / "old", {
        "PGW_KEY_SOURCE": "secretsmanager:x", "NO_STAGE2": "1", "PGW_CFN_STACK": "s", "PGW_CFN_RESOURCE": "EndpointGroup"})
    assert rc == 1 and "this PGW release has no endpoint bootstrap" in out
    assert any(c.startswith("cfn-signal -e 1 ") for c in calls) and not any(c.startswith("python -m") for c in calls)


@pytest.mark.skipif(shutil.which("bash") is None or not Path("/usr/bin/install").exists()
                    or shutil.which("gpg") is None, reason="needs bash and gpg")
def test_bootstrap_stub_run_installs_a_signed_release_hash_locked(tmp_path: Path) -> None:
    """PackageSigner: gpg, awk and sha256sum are the real programs; the release is signed by a throw-away key."""
    home = tempfile.mkdtemp(prefix="pgwgpg")  # short path: the agent's socket lives here
    env = {**os.environ, "GNUPGHOME": home}

    def gpg(*args: str) -> str:
        return subprocess.run(["gpg", "--batch", "--quiet", "--pinentry-mode", "loopback", "--passphrase", "",  # noqa: S603, S607
                               *args], check=True, capture_output=True, text=True, env=env).stdout

    rel = tmp_path / "release"
    rel.mkdir()
    wheel, lock = "pgw_sdk-0.1.0-cp311-abi3-manylinux_2_34_x86_64.whl", f"pgw-sdk-0.1.0-py312-linux-{os.uname().machine}.txt"
    try:
        for name in ("PGW test release", "Somebody else"):
            gpg("--quick-generate-key", f"{name} <test@example.invalid>", "ed25519", "sign", "never")
        fprs = [ln.split(":")[9] for ln in gpg("--with-colons", "--list-secret-keys").splitlines() if ln.startswith("fpr:")]
        (rel / wheel).write_text("wheel\n")  # what the curl stub "downloads" for a .whl address
        (rel / lock).write_text("click==8.1.7 --hash=sha256:" + "ab" * 32 + "\n")
        sums = "".join(f"{hashlib.sha256((rel / n).read_bytes()).hexdigest()}  {n}\n" for n in (lock, wheel))
        (rel / "SHA256SUMS").write_text(sums)
        gpg("--local-user", fprs[0], "--armor", "--detach-sign", "--output", str(rel / "SHA256SUMS.asc"),
            str(rel / "SHA256SUMS"))
        (rel / "pgw-release-key.asc").write_text(gpg("--armor", "--export", fprs[0]))
    finally:
        subprocess.run(["gpgconf", "--kill", "gpg-agent"], check=False, capture_output=True, env=env)  # noqa: S607
        shutil.rmtree(home, ignore_errors=True)
    base = {"PGW_KEY_SOURCE": "ssm:/pgw/key", "PGW_PACKAGE_URL": f"https://example.invalid/r/{wheel}",
            "PGW_PACKAGE_SHA256": hashlib.sha256(b"wheel\n").hexdigest(), "RELEASE_DIR": str(rel)}

    rc, out, calls, _ = _stub_run(tmp_path / "ok", {**base, "PGW_PACKAGE_SIGNER": fprs[0]})
    assert rc == 0, out
    assert f"release signature: valid, signed by {fprs[0]}; the dependencies are hash-locked" in out
    fetched = [c.rsplit("/", 1)[-1] for c in calls if c.startswith("curl") and "example.invalid/r/" in c]
    assert fetched == [wheel, "SHA256SUMS", "SHA256SUMS.asc", "pgw-release-key.asc", lock]
    installs = [c for c in calls if c.startswith("pip install")]
    assert len(installs) == 1 and installs[0].startswith("pip install -q --require-hashes --find-links ")
    assert installs[0].endswith(f"/opt/pgw-release/{lock}") and "extra-index-url" not in installs[0]

    def refused(name: str, **env_or_files: str) -> str:
        rc, out, calls, _ = _stub_run(tmp_path / name, {**base, "PGW_PACKAGE_SIGNER": fprs[0], **env_or_files})
        assert rc == 1 and ("nothing was installed" in out or "PackageSigner" in out), out
        assert not any(c.startswith(("pip install", "pgw ", "aws ", "systemctl", "python")) for c in calls), calls
        return out

    # a valid signature by another key; a short key id; a signed link; no address at all
    assert "is not signed by PackageSigner" in refused("other", PGW_PACKAGE_SIGNER=fprs[1])
    assert "40 hex digits" in refused("short", PGW_PACKAGE_SIGNER=fprs[0][-16:])
    assert "without a query part" in refused("link", PGW_PACKAGE_URL=base["PGW_PACKAGE_URL"] + "?X-Amz-Signature=ab")
    # the list was changed after signing; the list is intact but the dependency list on the server is another file
    (rel / "SHA256SUMS").write_text(sums.replace("ab", "cd", 1) if "ab" in sums else sums + "\n")
    assert "is not signed by PackageSigner" in refused("list")
    (rel / "SHA256SUMS").write_text(sums)
    (rel / lock).write_text("click==8.1.7 --hash=sha256:" + "cd" * 32 + "\n")
    assert "does not match its signed SHA256SUMS" in refused("lock")


@pytest.mark.skipif(shutil.which("bash") is None or not Path("/usr/bin/install").exists(), reason="needs bash")
def test_bootstrap_stub_run_as_a_plain_launch(tmp_path: Path) -> None:
    """The RunInstances path of the test kit: the package is there already, the key is a file, no CloudFormation."""
    key = tmp_path / "key"
    key.write_text("pgw_live_FILEKEYVALUE")
    rc, out, calls, root = _stub_run(tmp_path, {"PGW_KEY_SOURCE": f"file:{key}", "PGW_PREINSTALLED": "1",
                                                "PGW_PORT": "8001"}, preinstalled=True)
    assert rc == 0, out
    assert "READY: the endpoint answers on port 8001" in out
    assert not any(c.startswith(("pip", "aws", "cfn-signal", "cwagent", "dnf install -y -q python")) for c in calls), calls
    assert any(c.startswith("python -m pgw.sdk.endpoint_bootstrap") for c in calls)  # the same stage 2 as a stack's
    assert any(c.startswith("pgw setup --api-key-file") for c in calls)  # no --model: the key's own model
    unit = (root / "etc/systemd/system/pgw-endpoint.service").read_text()
    assert "--token-file" not in unit and unit.count("ExecStartPre=+") == 1 and "--model" not in unit
    assert _leaks(root, "FILEKEYVALUE") == ["run/pgw-endpoint/api-key"]
    # without a hash the release is pinned by version only, and the log says so
    rc, out, calls, _ = _stub_run(tmp_path / "index", {"PGW_KEY_SOURCE": "ssm:/pgw/key"})
    assert rc == 0 and "WARNING: no PackageSha256" in out
    assert any(c.startswith("pip download") and c.endswith("pgw-sdk==0.1.0") for c in calls)
    assert any(c.startswith("aws ssm get-parameter") and "--with-decryption" in c for c in calls)


@pytest.mark.skipif(shutil.which("bash") is None or not Path("/usr/bin/install").exists(), reason="needs bash")
def test_bootstrap_passes_the_chat_s_public_preview_mode_on_only_when_asked(tmp_path: Path) -> None:
    """PGW_CHAT_PREVIEW=1 (and its numeric limits) reach the service's environment; by default nothing does."""
    base = {"PGW_KEY_SOURCE": "secretsmanager:k", "PGW_PREINSTALLED": "1", "PGW_REGION": "us-east-2"}
    rc, out, _, root = _stub_run(tmp_path / "off", base, preinstalled=True)
    assert rc == 0, out
    assert "PGW_CHAT_PREVIEW" not in (root / "etc/pgw/endpoint.env").read_text()
    rc, out, _, root = _stub_run(tmp_path / "on", {
        **base, "PGW_CHAT_PREVIEW": "1", "PGW_CHAT_PREVIEW_RATE_PER_MIN": "3", "PGW_CHAT_PREVIEW_SESSION_MB": "2.5",
        "PGW_CHAT_PREVIEW_MAX_TOKENS": "256; rm -rf /"}, preinstalled=True)
    assert rc == 0, out
    env = (root / "etc/pgw/endpoint.env").read_text().splitlines()
    assert "PGW_CHAT_PREVIEW=1" in env and "PGW_CHAT_PREVIEW_RATE_PER_MIN=3" in env
    assert "PGW_CHAT_PREVIEW_SESSION_MB=2.5" in env
    assert not any(ln.startswith("PGW_CHAT_PREVIEW_MAX_TOKENS") for ln in env)  # only numbers go into the file
    assert "WARNING: PGW_CHAT_PREVIEW_MAX_TOKENS is not a number; ignored" in out
    rc, out, _, root = _stub_run(tmp_path / "typo", {**base, "PGW_CHAT_PREVIEW": "maybe",
                                                     "PGW_CHAT_PREVIEW_RATE_PER_MIN": "3"}, preinstalled=True)
    assert rc == 0 and "the public preview stays off" in out
    assert "PGW_CHAT_PREVIEW" not in (root / "etc/pgw/endpoint.env").read_text()


@pytest.mark.skipif(shutil.which("bash") is None or not Path("/usr/bin/install").exists(), reason="needs bash")
def test_the_servers_logs_are_rotated_by_size_so_that_a_busy_endpoint_cannot_fill_the_disk(tmp_path: Path) -> None:
    """endpoint.log gets a line per request (refused ones too) and used to grow without limit. Stage 2 installs a
    size-based rotation of its own, run every five minutes: 50 MB, five compressed generations, the file emptied in
    place because the service holds it open in append mode."""
    rc, out, calls, root = _stub_run(tmp_path, {"PGW_KEY_SOURCE": "secretsmanager:k", "PGW_PREINSTALLED": "1",
                                                "PGW_REGION": "us-east-2"}, preinstalled=True)
    assert rc == 0, out
    conf = (root / "etc/pgw/logrotate.conf").read_text()
    lines = [ln.strip() for ln in conf.splitlines()]
    assert lines[0] == f"{root}/var/log/pgw/*.log {{" and lines[-1] == "}"
    assert set(lines[1:-1]) == {"size 50M", "rotate 5", "compress", "copytruncate", "missingok", "notifempty"}
    units = root / "etc/systemd/system"
    service = (units / "pgw-logrotate.service").read_text()
    assert "Type=oneshot" in service and f"--state {root}/var/log/pgw/logrotate.state {root}/etc/pgw/logrotate.conf" in service
    assert "logrotate.state" not in conf and not "logrotate.state".endswith(".log")  # the state file is not rotated
    timer = (units / "pgw-logrotate.timer").read_text()
    assert "OnUnitActiveSec=300\n" in timer and "OnBootSec=300\n" in timer and "WantedBy=timers.target" in timer
    assert "systemctl enable --now pgw-logrotate.timer" in calls
    assert any(c.startswith("dnf install") and " logrotate" in c for c in calls)
    # the service appends (so emptying the file in place works) and its log is not world-readable
    unit = (units / "pgw-endpoint.service").read_text()
    assert f"StandardOutput=append:{root}/var/log/pgw/endpoint.log" in unit
    assert stat.S_IMODE((root / "var/log/pgw/endpoint.log").stat().st_mode) == 0o640
    # the CloudWatch agent ships the same file, so what rotation drops locally is still in the log group
    stage2 = STAGE2.read_text(encoding="utf-8")
    assert '"file_path": "/var/log/pgw/endpoint.log"' in stage2 and "RETENTION ON THE SERVER" in stage2
    logrotate = shutil.which("logrotate")
    if logrotate is None:
        return
    # the real program on this configuration: a log over the size is rotated and emptied in place, a small one is not
    small = tmp_path / "rot"
    small.mkdir()
    (small / "big.log").write_bytes(b"x" * 4096)
    (small / "tiny.log").write_bytes(b"y" * 10)
    test_conf = small / "conf"
    test_conf.write_text(conf.replace(f"{root}/var/log/pgw/*.log", f"{small}/*.log").replace("size 50M", "size 1k"))
    with open(small / "big.log", "ab") as held:  # the service's handle, in append mode
        r = subprocess.run([logrotate, "--state", str(small / "state"), str(test_conf)], capture_output=True,  # noqa: S603
                           text=True, check=False)
        assert r.returncode == 0, r.stderr
        assert (small / "big.log").stat().st_size == 0 and (small / "big.log.1.gz").exists()
        held.write(b"next line\n")
        held.flush()
        assert (small / "big.log").read_bytes() == b"next line\n"
    assert (small / "tiny.log").stat().st_size == 10 and not (small / "tiny.log.1.gz").exists()


# ---- what goes with the template -------------------------------------------------------------------------------

def test_launch_policy_is_scoped_to_the_name_prefix() -> None:
    policy = json.loads((DIR / "launch-policy.json").read_text(encoding="utf-8"))
    stmts = {s["Sid"]: s for s in policy["Statement"]}
    assert len(stmts) == len(policy["Statement"])
    services = set()
    for sid, s in stmts.items():
        actions = [s["Action"]] if isinstance(s["Action"], str) else s["Action"]
        assert s["Effect"] == "Allow" and all("*" not in a for a in actions), sid  # no wildcard action anywhere
        services |= {a.split(":")[0] for a in actions}
        resources = [s["Resource"]] if isinstance(s["Resource"], str) else s["Resource"]
        if resources == ["*"]:  # only lookups, checks, or a statement with a condition
            assert "Condition" in s or all(re.search(r":(Describe|List|Validate|Get)", a) for a in actions), sid
        else:
            assert all("pgw-ep-" in r or "pgw-test-" in r or "ami-amazon-linux" in r
                       or r.startswith("arn:aws:cloudfront::ACCOUNT_ID:")  # ids AWS chooses: this account's only
                       or r == "arn:aws:route53:::hostedzone/HOSTED_ZONE_ID" for r in resources), sid
    assert services == {"cloudformation", "s3", "iam", "secretsmanager", "logs", "autoscaling", "elasticloadbalancing",
                        "scheduler", "ec2", "ssm", "acm", "route53", "cloudfront", "wafv2"}
    # Access public: CloudFront in the same account; its function carries the name prefix, the other CloudFront
    # resources have ids AWS chooses, so they are limited to this account and to these actions
    front = stmts["CloudFrontInFrontOfThePublicEndpoint"]
    assert all(a.startswith("cloudfront:") for a in front["Action"]) and all(
        r.startswith("arn:aws:cloudfront::ACCOUNT_ID:") for r in front["Resource"])
    assert "cloudfront:CreateInvalidation" not in front["Action"] and "cloudfront:CreateKeyGroup" not in front["Action"]
    assert stmts["CloudFrontFunctionNamedPgwEp"]["Resource"] == "arn:aws:cloudfront::ACCOUNT_ID:function/pgw-ep-*"
    assert "vpcorigin.cloudfront.amazonaws.com" in stmts["ServiceLinkedRolesOnFirstUse"]["Condition"]["StringEquals"][
        "iam:AWSServiceName"]
    # the certificate is only looked up; DNS: one record set in the one hosted zone the customer names
    assert stmts["CertificateLookup"]["Action"] == ["acm:DescribeCertificate", "acm:ListCertificates"]
    assert "route53:ChangeResourceRecordSets" in stmts["RecordInTheOneHostedZone"]["Action"]
    assert stmts["PassThoseRolesToServersAndTheScheduler"]["Condition"]["StringEquals"]["iam:PassedToService"] == [
        "ec2.amazonaws.com", "scheduler.amazonaws.com"]
    assert "iam:CreateUser" not in json.dumps(policy) and "iam:CreateAccessKey" not in json.dumps(policy)
    # the names the template gives match the prefixes the policy allows
    text = TEMPLATE.read_text(encoding="utf-8")
    assert text.count('!Join ["-", [pgw-ep, ') == 7 and 'LogGroupName: !Sub "/pgw/${AWS::StackName}"' in text
    readme = (DIR / "README.md").read_text(encoding="utf-8")
    assert "launch-policy.json" in readme and "start with `pgw-ep-`" in readme


def test_readme_is_short_first_and_labels_what_was_launched_and_what_was_not(tpl: dict[str, Any]) -> None:
    text = (DIR / "README.md").read_text(encoding="utf-8")
    head, sep, ref = text.partition("\n## Reference")
    assert sep and "launched for real three times" in head and "has not been tested yet" in head
    assert re.findall(r"^\d\. ", head, re.M) == ["1. ", "2. ", "3. "] and "quickcreate?templateURL=" in head
    assert len(head.splitlines()) <= 40
    for word in ("placement group", "PrivateLink", "peering", "Terraform"):
        assert word not in head  # advanced material stays in the reference
    assert "param_ApiKey" not in text and "Never pre-fill `ApiKey`" in ref
    for word in ("launched three times", "untested", "not launched", "design only", "Not built or run", "to verify", "PrivateLink",
                 "RunInstances", "runinstances_test.sh", "RELEASE SIGNATURE HOOK", "no release has been signed with a real release key yet",
                 "aws.amazon.com/privatelink/pricing", "No placement", "vendor lifecycle role", "DrainSeconds"):
        assert word in ref, word
    assert not re.search(r"\$0\.\d+ per (GB|gigabyte)", text)  # no per-gigabyte prices of our own
    for name in tpl["Parameters"]:
        assert f"`{name}`" in ref, name
    for name in tpl["Outputs"]:
        assert f"`{name}`" in ref, name
    for name in ("bootstrap.sh", "runinstances_test.sh", "launch-policy.json", "endpoint.Dockerfile",
                 "embed_bootstrap.py"):
        assert (DIR / name).is_file() and name in ref


def test_customer_page_says_what_it_is_and_what_was_launched(tpl: dict[str, Any]) -> None:
    text = DOC.read_text(encoding="utf-8")
    assert text.startswith("# ") and "launched in a real AWS account three times" in text and "not been tested yet" in text
    for word in ("EndpointUrl", "AccessTokenSecret", "TryIt", "PackageVersion", "UpdatePolicy=approve",
                 "vendor lifecycle role", "releases are not signed", "Removing it", "2026-12-01", "We cannot see them",
                 "We have no access"):
        assert word in text, word
    for name in re.findall(r"`([A-Z][A-Za-z]+)`", text):  # every stack name the page uses exists
        assert name in tpl["Parameters"] or name in tpl["Outputs"], name
    # the prices quoted are the ones the test tooling records, with their date
    sys.path.insert(0, str(PGW / "deploy" / "aws"))
    try:
        import awsrun
    finally:
        sys.path.pop(0)
    for kind, price in re.findall(r"\| ([cmr]\di\.8xlarge)[^|]*\| \$(\d+\.\d+) \|", text):
        assert abs(awsrun.PRICES[kind] - float(price)) < 0.006, kind
    assert len(re.findall(r"\| [cmr]\di\.8xlarge", text)) == 5


def test_container_file_keeps_the_key_out_and_says_it_was_not_built() -> None:
    text = (DIR / "endpoint.Dockerfile").read_text(encoding="utf-8")
    assert "NOT BUILT OR RUN" in text
    instr = [ln for ln in text.splitlines() if ln and not ln.startswith("#")]
    assert any(ln.startswith("USER 10001") for ln in instr) and "sha256sum -c" in text
    assert re.search(r"^ARG PYTHON_IMAGE=\S+@sha256:[0-9a-f]{64}$", text, re.M)  # the base image pinned by digest
    for ln in instr:  # the key is a mounted file: never a build argument or an environment value
        if ln.startswith(("ARG", "ENV")) or ln.lstrip().startswith("PGW_"):
            assert "API_KEY" not in ln and "pgw_live" not in ln, ln
    assert "--api-key-file" in text and "pgw setup" in text and "pgw sdk serve" in text


def test_cfn_lint_when_installed() -> None:
    exe = shutil.which("cfn-lint")
    if exe is None:
        pytest.skip("cfn-lint is not installed (pip install cfn-lint)")
    r = subprocess.run([exe, str(TEMPLATE)], capture_output=True, text=True, check=False, timeout=300)  # noqa: S603
    assert r.returncode == 0, r.stdout + r.stderr


def test_security_group_descriptions_use_only_characters_ec2_accepts() -> None:
    """EC2 rejects a rule or group description with any character outside its set (the first real launch failed
    on an apostrophe: "Invalid rule description")."""
    import re

    allowed = re.compile(r"^[a-zA-Z0-9. _\-:/()#,@\[\]+=&;{}!$*]{0,255}$")
    text = (Path(__file__).resolve().parents[2] / "deploy/aws/customer/pgw-customer.yaml").read_text()
    blocks = re.findall(r"Type: AWS::EC2::SecurityGroup(?:Ingress|Egress)?\n(.*?)(?=\n  [A-Za-z0-9]+:\n|\Z)", text, re.S)
    assert blocks
    found = [d.strip().rstrip("}").strip() for b in blocks for d in re.findall(r"(?:Group)?Description: ([^\n]*)", b)]
    assert len(found) >= 8
    bad = [d for d in found if not allowed.match(d)]
    assert not bad, bad


# ---- reaching the endpoint, and its access token ----------------------------------------------------------------

def _value(x: Any, params: dict[str, str]) -> Any:
    """Evaluate the few intrinsic functions the Rules and the range conditions use, for given parameter values."""
    if isinstance(x, list):
        return [_value(v, params) for v in x]
    if not isinstance(x, dict):
        return x
    (fn, arg), = x.items()
    if fn == "Ref":
        return params[arg]
    if fn == "Fn::Sub":
        return re.sub(r"\$\{(\w+)\}", lambda m: params[m.group(1)], arg)
    if fn == "Fn::Split":
        return _value(arg[1], params).split(arg[0])
    if fn == "Fn::Select":
        return _value(arg[1], params)[int(arg[0])]
    if fn == "Fn::Equals":
        a, b = (_value(v, params) for v in arg)
        return a == b
    if fn == "Fn::Not":
        return not _value(arg[0], params)
    if fn == "Fn::And":
        return all(_value(v, params) for v in arg)
    if fn == "Fn::Or":
        return any(_value(v, params) for v in arg)
    if fn == "Condition":
        return _value(CONDITIONS[arg], params)
    raise AssertionError(f"unexpected function {fn}")


CONDITIONS: dict[str, Any] = yaml.load(TEMPLATE.read_text(encoding="utf-8"), Loader=_Cfn)["Conditions"]  # noqa: S506


def _refused(tpl: dict[str, Any], **given: str) -> list[str]:
    """What the stack form answers to these parameter values: every failed pattern and rule (empty: accepted)."""
    spec = tpl["Parameters"]
    params = {k: str(v.get("Default", "x")) for k, v in spec.items()} | {"ServiceZoneId": "use2-az2", **given}
    out = []
    for k, v in params.items():
        if "AllowedPattern" in spec[k] and not re.fullmatch(spec[k]["AllowedPattern"], v):
            out.append(f"{k}: pattern")
        if "AllowedValues" in spec[k] and v not in [str(a) for a in spec[k]["AllowedValues"]]:
            out.append(f"{k}: value")
    for name, rule in tpl["Rules"].items():
        if "RuleCondition" not in rule or _value(rule["RuleCondition"], params):
            out += [f"{name}: {a['AssertDescription']}" for a in rule["Assertions"] if not _value(a["Assert"], params)]
    return out


CERT = "arn:aws:acm:us-east-2:111122223333:certificate/0f1e2d3c-4b5a-6978-8695-a4b3c2d1e0f9"


def test_a_public_address_needs_a_certificate_unless_the_named_test_switch_is_on(tpl: dict[str, Any]) -> None:
    assert _refused(tpl) == []  # the defaults: private, token required
    for name in ("InternetFacing", "AllowUnencryptedTest"):
        assert tpl["Parameters"][name]["Default"] == "no" and tpl["Parameters"][name]["AllowedValues"] == ["no", "yes"]
    # a public address with an allow-list and no certificate: refused, and the reason says what is missing
    plain = {"InternetFacing": "yes", "AllowedCidr": "198.51.100.7/32"}
    got = _refused(tpl, **plain)
    assert len(got) == 1 and got[0].startswith("InternetFacingNeedsACertificate") and "CertificateArn" in got[0]
    assert _refused(tpl, **plain, CertificateArn=CERT) == []
    assert _refused(tpl, **plain, CertificateArn=CERT, DomainName="llm.example.com", HostedZoneId="Z0123456789ABC") == []
    # the one way around it is a switch whose name says what it does; it does nothing else
    assert _refused(tpl, **plain, AllowUnencryptedTest="yes") == []
    assert "unencrypted" in tpl["Parameters"]["AllowUnencryptedTest"]["Description"]
    for wrong in ({"AllowUnencryptedTest": "yes"}, {**plain, "AllowUnencryptedTest": "yes", "CertificateArn": CERT}):
        assert [r.split(":")[0] for r in _refused(tpl, **wrong)] == ["UnencryptedTestIsForInternetFacingOnly"], wrong
    # never without an allow-list, never the whole internet, never without the token
    assert [r.split(":")[0] for r in _refused(tpl, InternetFacing="yes", CertificateArn=CERT)] == [
        "InternetFacingNeedsAnAllowList"]
    assert "AllowedCidr: pattern" in _refused(tpl, **{**plain, "AllowedCidr": "0.0.0.0/0"}, CertificateArn=CERT)
    assert [r.split(":")[0] for r in _refused(tpl, **plain, CertificateArn=CERT, RequireToken="no")] == [
        "InternetFacingNeedsAnAllowList"]
    # a name needs its certificate, a record needs its name, an own token needs the token to be required
    assert [r.split(":")[0] for r in _refused(tpl, DomainName="llm.example.com")] == ["DomainNameNeedsACertificate"]
    assert [r.split(":")[0] for r in _refused(tpl, HostedZoneId="Z0123456789ABC")] == ["HostedZoneNeedsADomainName"]
    own = "arn:aws:secretsmanager:us-east-2:111122223333:secret:prod/llm-token-AbCdEf"
    assert _refused(tpl, AccessTokenSecretArn=own) == []
    assert [r.split(":")[0] for r in _refused(tpl, AccessTokenSecretArn=own, RequireToken="no")] == [
        "OwnTokenNeedsRequireToken"]
    # a token typed into the form: alone, with the token required; never together with a secret of one's own
    assert _refused(tpl, AccessToken="t" * 43) == []
    assert [r.split(":")[0] for r in _refused(tpl, AccessToken="t" * 43, AccessTokenSecretArn=own)] == [
        "OwnTokenIsOneOfTheTwo"]
    assert [r.split(":")[0] for r in _refused(tpl, AccessToken="t" * 43, RequireToken="no")] == [
        "OwnTokenIsOneOfTheTwo"]
    # no customer-facing text of the template tells a test story or names a conversation
    text = TEMPLATE.read_text(encoding="utf-8").split("# BEGIN bootstrap.sh")[0]
    assert "FOR A TEST ONLY" not in text and "this conversation" not in text.lower()


def test_tls_listener_on_the_network_load_balancer(tpl: dict[str, Any]) -> None:
    res = tpl["Resources"]
    listener = res["Listener"]["Properties"]
    assert listener["Protocol"] == {"Fn::If": ["WithTls", "TLS", "TCP"]}  # an NLB listener: TLS or TCP, never HTTP(S)
    assert listener["Port"] == {"Fn::If": ["WithTls", 443, {"Ref": "EndpointPort"}]}
    assert listener["Certificates"]["Fn::If"][1] == [{"CertificateArn": {"Ref": "CertificateArn"}}]
    # TLS 1.2 and 1.3 only, and no policy at all on a TCP listener (the API refuses one there)
    assert listener["SslPolicy"] == {"Fn::If": ["WithTls", "ELBSecurityPolicy-TLS13-1-2-2021-06", {"Ref": "AWS::NoValue"}]}
    assert tpl["Conditions"]["WithTls"] == {"Fn::Not": [{"Fn::Equals": [{"Ref": "CertificateArn"}, ""]}]}
    # the load balancer ends TLS; the servers get TCP and are health-checked over HTTP on the same port
    tg = res["TargetGroup"]["Properties"]
    assert tg["Protocol"] == "TCP" and tg["HealthCheckProtocol"] == "HTTP" and "HealthCheckPort" not in tg
    assert res["LoadBalancer"]["Properties"]["Type"] == "network"
    cert = tpl["Parameters"]["CertificateArn"]["AllowedPattern"]
    assert re.fullmatch(cert, CERT) and re.fullmatch(cert, CERT.replace("arn:aws:", "arn:aws-us-gov:"))
    assert not re.fullmatch(cert, "arn:aws:iam::111122223333:server-certificate/x")
    # the optional record: an alias to the load balancer in the customer's own zone, only when a zone is given
    record = res["DomainRecord"]
    assert record["Type"] == "AWS::Route53::RecordSet" and record["Condition"] == "WithRecord"
    assert record["Properties"]["AliasTarget"]["HostedZoneId"] == {"Fn::GetAtt": "LoadBalancer.CanonicalHostedZoneID"}
    assert record["Properties"]["Name"] == {"Ref": "DomainName"}
    # with a name, every output uses it (the certificate would not match the load balancer's own name)
    for name in ("EndpointUrl", "Connect", "TryIt", "TryItPython"):
        host = tpl["Outputs"][name]["Value"]["Fn::Sub"][1]["Host"]
        assert host["Fn::If"][0] == "ViaCloudFront" and host["Fn::If"][2] == {
            "Fn::If": ["WithName", {"Ref": "DomainName"}, {"Fn::GetAtt": "LoadBalancer.DNSName"}]}, name
        assert tpl["Outputs"][name]["Value"]["Fn::Sub"][1]["Scheme"] == {"Fn::If": ["Https", "https", "http"]}
    assert tpl["Conditions"]["Https"] == {"Fn::Or": [{"Condition": "WithTls"}, {"Condition": "ViaCloudFront"}]}


def test_allow_list_of_up_to_eight_ranges(tpl: dict[str, Any]) -> None:
    pattern = tpl["Parameters"]["AllowedCidr"]["AllowedPattern"]
    eight = ",".join(f"198.51.100.{i}/32" for i in range(8))
    for ok in ("", "10.20.0.0/16", "198.51.100.7/32,203.0.113.0/24", "10.0.0.0/8", eight):
        assert re.fullmatch(pattern, ok), ok
    for bad in ("0.0.0.0/0", "10.0.0.0/7", "198.51.100.7", "198.51.100.7/32, 203.0.113.0/24", "198.51.100.7/32,",
                eight + ",198.51.100.9/32", "198.51.100.7/33", "198.51.100.7/32;203.0.113.0/24", "a'b"):
        assert not re.fullmatch(pattern, bad), bad
    res, cond = tpl["Resources"], tpl["Conditions"]
    port = {"Fn::If": ["WithTls", 443, {"Ref": "EndpointPort"}]}
    for given, count in (("", 0), ("10.20.0.0/16", 1), ("198.51.100.7/32,203.0.113.0/24,10.1.0.0/16", 3), (eight, 8)):
        params = {"AllowedCidr": given, "Access": "private"}
        admitted = [given.split(",")[0]] if given else []  # the first range is in the load balancer's own group
        for i in range(2, 9):
            rule = res[f"AllowedRange{i}"]
            assert rule["Type"] == "AWS::EC2::SecurityGroupIngress" and rule["Condition"] == f"Range{i}"
            props = rule["Properties"]
            assert props["GroupId"] == {"Ref": "LoadBalancerSecurityGroup"} and props["IpProtocol"] == "tcp"
            assert props["FromPort"] == props["ToPort"] == port
            if _value(cond[f"Range{i}"], params):
                admitted.append(_value(props["CidrIp"], params))
        assert admitted == [c for c in given.split(",") if c] and len(admitted) == count, given


def test_no_output_holds_a_secret_and_the_token_is_one_step_away(tpl: dict[str, Any]) -> None:
    out, res = tpl["Outputs"], tpl["Resources"]
    secret_inputs = {k for k, v in tpl["Parameters"].items() if v.get("NoEcho")}
    assert secret_inputs == {"ApiKey", "AccessToken"}
    text = json.dumps(out)
    assert "{{resolve:" not in text and "ApiKeySecret" not in text
    for name, o in out.items():
        assert not (_refs(o) & secret_inputs), name
        for n in _walk(o):  # a secret is only ever named (Ref gives its ARN); nothing reads an attribute of one
            if isinstance(n, dict) and "Fn::GetAtt" in n:
                att = n["Fn::GetAtt"]
                assert res[att.split(".")[0] if isinstance(att, str) else att[0]]["Type"] != "AWS::SecretsManager::Secret"
    which = {"Fn::If": ["MakeToken", {"Ref": "EndpointToken"}, {"Ref": "AccessTokenSecretArn"}]}
    assert out["AccessTokenSecret"]["Value"] == {"Fn::If": ["WithToken", which, "none"]}
    # one line that sets what every OpenAI client reads; the token is fetched by the customer's own command line
    connect = out["Connect"]["Value"]["Fn::Sub"]
    assert connect[0] == "export OPENAI_BASE_URL=${Scheme}://${Host}${Port}/v1 OPENAI_API_KEY=${Key}"
    key = connect[1]["Key"]["Fn::If"]
    assert key[0] == "WithToken" and key[2] == "not-needed" and key[1]["Fn::Sub"][1] == {"Secret": which}
    assert key[1]["Fn::Sub"][0] == ('"$(aws secretsmanager get-secret-value --region ${AWS::Region} --secret-id ${Secret} '
                                    '--query SecretString --output text)"')
    py = out["TryItPython"]["Value"]["Fn::Sub"]
    assert py[0].startswith("python3 -c 'import boto3, openai; ") and py[0].endswith("'") and py[0].count("'") == 2
    assert py[1]["Key"]["Fn::If"][1]["Fn::Sub"][0] == (
        'boto3.client("secretsmanager", region_name="${AWS::Region}").get_secret_value(SecretId="${Secret}")["SecretString"]')
    # a link to the secret's page in the customer's console: it names the secret the stack made, nothing more
    link = out["AccessTokenConsole"]["Value"]["Fn::If"]
    assert link[0] == "MakeToken" and link[1]["Fn::Sub"][0] == (
        "https://${Console}/secretsmanager/secret?name=${Name}&region=${AWS::Region}")
    assert link[1]["Fn::Sub"][1]["Name"] == res["EndpointToken"]["Properties"]["Name"]
    assert link[1]["Fn::Sub"][1]["Console"]["Fn::If"][:2] == ["GovCloud", "console.amazonaws-us-gov.com"]
    assert out["ClientSecurityGroup"]["Value"] == {"Ref": "ClientSecurityGroup"}
    assert out["Encryption"]["Value"]["Fn::If"][0] == "ViaCloudFront"
    enc = out["Encryption"]["Value"]["Fn::If"][2]["Fn::If"]
    assert enc[0] == "WithTls" and enc[2]["Fn::If"][0] == "Public" and enc[2]["Fn::If"][1].startswith("NONE")
    # RequireToken no: the description states the trade-off in one sentence
    assert "cannot tell callers apart" in tpl["Parameters"]["RequireToken"]["Description"]


def test_platform_copy_of_the_template_is_identical() -> None:
    assert (PGW / "src" / "pgw" / "platform" / "aws" / "pgw-customer.yaml").read_bytes() == TEMPLATE.read_bytes()


# ---- Access public: Amazon CloudFront in the customer's account, in front of the internal load balancer -------------

def test_access_is_private_by_default_and_public_is_one_choice(tpl: dict[str, Any]) -> None:
    access = tpl["Parameters"]["Access"]
    assert access["Default"] == "private" and access["AllowedValues"] == ["private", "public"]
    text = " ".join(access["Description"].split())
    assert "reachable from the internet over HTTPS" in text and "protected by the access token" in text
    assert "choose private to keep it inside your network" in text
    group = next(g for g in tpl["Metadata"]["AWS::CloudFormation::Interface"]["ParameterGroups"]
                 if "Access" in g["Parameters"])
    assert group["Parameters"][0] == "Access"
    assert tpl["Conditions"]["ViaCloudFront"] == {"Fn::Equals": [{"Ref": "Access"}, "public"]}
    assert _refused(tpl) == [] and _refused(tpl, Access="public") == []  # one choice, nothing else to fill in
    assert _refused(tpl, Access="public", AllowedCidr="198.51.100.7/32,203.0.113.0/24") == []
    # the token is what protects a public address; the own-certificate way and the test switch are other choices
    assert len(_refused(tpl, Access="public", RequireToken="no")) == 1
    assert len(_refused(tpl, Access="public", CertificateArn=CERT)) == 1
    assert _refused(tpl, Access="public", InternetFacing="yes", AllowedCidr="198.51.100.7/32", CertificateArn=CERT)
    assert _refused(tpl, Access="public", AllowUnencryptedTest="yes")
    assert len(_refused(tpl, AccessLogs="yes")) == 1 and _refused(tpl, Access="public", AccessLogs="yes") == []
    # every resource of the public way exists only with that choice
    for name, r in tpl["Resources"].items():
        if r["Type"].startswith(("AWS::CloudFront::", "AWS::S3::")):
            assert r["Condition"] in ("ViaCloudFront", "WithAccessLogs"), name
    assert tpl["Conditions"]["WithAccessLogs"]["Fn::And"][0] == {"Condition": "ViaCloudFront"}


def test_public_access_keeps_the_origin_private_and_reachable_from_cloudfront_only(tpl: dict[str, Any]) -> None:
    res = tpl["Resources"]
    # the load balancer stays internal (internet-facing only with the customer's own certificate, another choice)
    assert res["LoadBalancer"]["Properties"]["Scheme"] == {"Fn::If": ["Public", "internet-facing", "internal"]}
    rules = res["LoadBalancerSecurityGroup"]["Properties"]["SecurityGroupIngress"]["Fn::If"][1]
    assert len(rules) == 2  # 55 (the prefix list's weight) + 1 of the 60 rules a security group may have
    port = {"Ref": "EndpointPort"}
    assert rules[0]["FromPort"] == rules[0]["ToPort"] == port and set(rules[0]) == {
        "IpProtocol", "FromPort", "ToPort", "Description", "SourcePrefixListId"}
    assert rules[1]["SourceSecurityGroupId"] == {"Ref": "ClientSecurityGroup"}
    lists = [n for n in _walk(rules[0]["SourcePrefixListId"]) if isinstance(n, str) and n.startswith("pl-")]
    assert "pl-b6a144df" in lists and lists[-1] == "pl-0000-set-CloudFrontPrefixListId-for-this-region"
    assert rules[0]["SourcePrefixListId"]["Fn::If"][:2] == ["OwnPrefixList", {"Ref": "CloudFrontPrefixListId"}]
    # AllowedCidr is then enforced at CloudFront, never as a rule that lets a range past it
    for i in range(2, 9):
        assert tpl["Conditions"][f"Range{i}"]["Fn::And"][0] == {"Fn::Not": [{"Condition": "ViaCloudFront"}]}
    origin = res["VpcOrigin"]["Properties"]["VpcOriginEndpointConfig"]
    assert origin["Arn"] == {"Ref": "LoadBalancer"} and origin["HTTPPort"] == port
    assert origin["OriginProtocolPolicy"] == "http-only" and res["VpcOrigin"]["DependsOn"] == "Listener"
    assert "InternetGatewayAttachment" in _refs(res["VpcOrigin"])  # the VPC's internet gateway is attached first
    # servers: still in from the load balancer only (asserted above), and the group still replaces and signals
    assert res["EndpointGroup"]["Properties"]["TargetGroupARNs"] == [{"Ref": "TargetGroup"}]
    assert not _refs(res["EndpointGroup"]) & {"Distribution", "VpcOrigin", "Gate"}


def test_public_access_is_https_only_passes_the_token_on_and_caches_and_logs_nothing(tpl: dict[str, Any]) -> None:
    res = tpl["Resources"]
    conf = res["Distribution"]["Properties"]["DistributionConfig"]
    assert conf["Enabled"] is True and conf["ViewerCertificate"] == {"CloudFrontDefaultCertificate": True}
    assert "Aliases" not in conf  # the AWS name only: no name of the provider's, none the customer has to own
    named = [{k: v for k, v in o.items() if k != "OriginCustomHeaders"} for o in conf["Origins"]]
    assert "pgw" not in json.dumps(named).lower().replace("vpcorigin", "")
    behavior = conf["DefaultCacheBehavior"]
    assert behavior["ViewerProtocolPolicy"] == "https-only" and "CacheBehaviors" not in conf
    assert behavior["CachePolicyId"] == "4135ea2d-6df8-44a3-9df3-4b5a84be39ad"  # AWS managed: CachingDisabled
    assert behavior["Compress"] is False and set(behavior["AllowedMethods"]) >= {"POST", "GET", "DELETE", "OPTIONS"}
    assert {e["ErrorCachingMinTTL"] for e in conf["CustomErrorResponses"]} == {0}
    assert {e["ErrorCode"] for e in conf["CustomErrorResponses"]} >= {400, 403, 404, 500, 502, 503, 504}
    # everything the caller sent goes to the endpoint: Authorization, the Host the browser used, cookies, the query
    assert behavior["OriginRequestPolicyId"] == {"Ref": "PassEverything"}
    passed = res["PassEverything"]["Properties"]["OriginRequestPolicyConfig"]
    assert passed["HeadersConfig"]["HeaderBehavior"] == "allViewerAndWhitelistCloudFront"
    assert "CloudFront-Viewer-TLS" in passed["HeadersConfig"]["Headers"]
    assert passed["CookiesConfig"] == {"CookieBehavior": "all"}
    assert passed["QueryStringsConfig"] == {"QueryStringBehavior": "all"}
    # no access log unless asked for, and then without cookies (CloudFront's log never has bodies or Authorization)
    assert conf["Logging"]["Fn::If"][0] == "WithAccessLogs" and conf["Logging"]["Fn::If"][2] == {"Ref": "AWS::NoValue"}
    assert conf["Logging"]["Fn::If"][1]["IncludeCookies"] is False
    bucket = res["AccessLogBucket"]
    assert bucket["DeletionPolicy"] == "Retain" and set(
        bucket["Properties"]["PublicAccessBlockConfiguration"].values()) == {True}
    assert bucket["Properties"]["LifecycleConfiguration"]["Rules"][0]["ExpirationInDays"] == {"Ref": "LogRetentionDays"}
    # streamed answers: the longest wait CloudFront allows between two pieces, and no limit on the whole answer
    (origin,) = conf["Origins"]
    assert origin["VpcOriginConfig"] == {"VpcOriginId": {"Fn::GetAtt": "VpcOrigin.Id"}, "OriginReadTimeout": 120,
                                         "OriginKeepaliveTimeout": 60}
    assert origin["DomainName"] == {"Fn::GetAtt": "LoadBalancer.DNSName"} and "CustomOriginConfig" not in origin
    # HSTS on every answer; no CORS header is added
    headers = res["AnswerHeaders"]["Properties"]["ResponseHeadersPolicyConfig"]
    assert headers["SecurityHeadersConfig"]["StrictTransportSecurity"]["AccessControlMaxAgeSec"] == 31536000
    assert "CorsConfig" not in headers and behavior["ResponseHeadersPolicyId"] == {"Ref": "AnswerHeaders"}
    # no framing of any answer: the chat sets it itself, CloudFront adds it to everything else
    assert headers["SecurityHeadersConfig"]["FrameOptions"] == {"FrameOption": "DENY", "Override": False}
    assert conf["WebACLId"] == {"Fn::If": ["WithWebAcl", {"Ref": "WebAclArn"}, {"Ref": "AWS::NoValue"}]}
    # the outputs: an https address without a port; the service is told that TLS ends in front of it
    out = tpl["Outputs"]
    for name in ("EndpointUrl", "ChatUrl", "Connect", "TryIt", "TryItPython"):
        sub = out[name]["Value"]["Fn::Sub"][1]
        assert sub["Host"]["Fn::If"][:2] == ["ViaCloudFront", {"Fn::GetAtt": "Distribution.DomainName"}], name
        assert sub["Port"]["Fn::If"][:2] == ["Https", ""], name
    assert out["ChatUrl"]["Value"]["Fn::Sub"][0] == "${Scheme}://${Host}${Port}/chat"
    assert "plain HTTP" in out["Encryption"]["Value"]["Fn::If"][1]  # the hop inside the VPC is said plainly
    # nothing is cached, on any path, for any method, error answers included (asserted above: the managed
    # CachingDisabled policy on the only behaviour, and 0 seconds for every error code CloudFront would keep)
    assert "CachePolicyId" in behavior and "ForwardedValues" not in behavior and "MinTTL" not in behavior
    assert "DefaultTTL" not in behavior and "MaxTTL" not in behavior and "OriginShield" not in origin


def test_the_stack_states_what_stands_in_front_and_the_service_derives_the_trust(
        tpl: dict[str, Any], tmp_path: Path) -> None:
    """Forwarded-header trust per configuration. The template passes ONE fact (cloudfront, tls or direct); stage 2
    hands it to the service unchanged; ``pgw sdk serve`` derives the hops and the headers from it. The old settings
    that said "TLS in front" and "N hops" separately are gone: with the customer's certificate on the load balancer
    they made the chat believe headers the load balancer never sets."""
    res = tpl["Resources"]
    conf_text, names = next(p for p in _user_data_parts(tpl) if isinstance(p, dict))["Fn::Sub"]
    assert "PGW_FRONT_DOOR='${FrontDoor}'" in conf_text
    assert names["FrontDoor"] == {"Fn::If": ["ViaCloudFront", "cloudfront", {"Fn::If": ["WithTls", "tls", "direct"]}]}
    assert "PGW_ORIGIN_SECRET_SOURCE='${OriginSecretSource}'" in conf_text
    assert names["OriginSecretSource"] == {"Fn::If": ["ViaCloudFront", {"Fn::Sub": "secretsmanager:${OriginSecret}"}, ""]}
    both = BOOTSTRAP.read_text(encoding="utf-8") + STAGE2.read_text(encoding="utf-8")
    template_text = TEMPLATE.read_text(encoding="utf-8")
    for gone in ("PGW_TLS_FRONT_DOOR", "PGW_PROXY_HOPS", "PGW_SERVE_TRUSTED_PROXY", "PGW_SERVE_FORWARDED_HOPS"):
        assert gone not in both and gone not in template_text, gone
    # the load balancer: a network load balancer in front of INSTANCE targets over TCP keeps the caller's address
    # on the connection (the default for instance targets; the template states it), and adds no header: that is
    # why 0 hops with the address from the socket is right for "tls" and "direct"
    assert res["LoadBalancer"]["Properties"]["Type"] == "network"
    group = res["TargetGroup"]["Properties"]
    assert group["TargetType"] == "instance" and group["Protocol"] == "TCP"
    assert {"Key": "preserve_client_ip.enabled", "Value": "true"} in group["TargetGroupAttributes"]
    assert "proxy_protocol_v2.enabled" not in json.dumps(group)  # the service does not speak it
    assert res["Listener"]["Properties"]["Protocol"] == {"Fn::If": ["WithTls", "TLS", "TCP"]}

    # the origin secret: made by the stack, added by CloudFront to every request, readable by the servers' role
    secret = res["OriginSecret"]
    assert secret["Type"] == "AWS::SecretsManager::Secret" and secret["Condition"] == "ViaCloudFront"
    assert secret["Properties"]["GenerateSecretString"] == {"PasswordLength": 43, "ExcludePunctuation": True}
    dist = res["Distribution"]["Properties"]["DistributionConfig"]
    assert dist["Origins"][0]["OriginCustomHeaders"] == [{
        "HeaderName": "X-PGW-Origin-Verify",
        "HeaderValue": {"Fn::Sub": "{{resolve:secretsmanager:${OriginSecret}:SecretString}}"}}]
    from pgw.sdk.serve_guard import ORIGIN_SECRET_HEADER

    assert ORIGIN_SECRET_HEADER == "X-PGW-Origin-Verify"  # noqa: S105 - a header name
    # its value is in no output, no user data, no tag; only its ARN is named
    assert tpl["Outputs"]["OriginSecret"]["Value"] == {"Fn::If": ["ViaCloudFront", {"Ref": "OriginSecret"}, "none"]}
    assert template_text.count("{{resolve:") == 1
    # rotation: the serial is in the distribution only, so that raising it makes CloudFront take the new value
    assert tpl["Parameters"]["OriginSecretSerial"]["Default"] == 1
    assert "${OriginSecretSerial}" in dist["Comment"]["Fn::Sub"]
    used = [name for name, r in res.items() if "OriginSecretSerial" in _refs(r)]
    assert used == ["Distribution"]  # raising it never replaces a server

    if shutil.which("bash") is None or not Path("/usr/bin/install").exists():
        return
    from pgw.sdk.cli import _serve_guard

    arn = "arn:aws:secretsmanager:us-east-2:111122223333:secret:s-origin-secret-ab12"
    base = {"PGW_KEY_SOURCE": "secretsmanager:k", "PGW_PREINSTALLED": "1", "PGW_REGION": "us-east-2"}
    want = {"cloudfront": ("cloudfront", 1), "tls": ("tls", 0), "direct": ("direct", 0)}
    for kind, (door, hops) in want.items():
        extra = {"PGW_ORIGIN_SECRET_SOURCE": f"secretsmanager:{arn}"} if kind == "cloudfront" else {}
        rc, out, calls, root = _stub_run(tmp_path / kind, {**base, "PGW_FRONT_DOOR": kind, **extra}, preinstalled=True)
        assert rc == 0, out
        settings = dict(ln.split("=", 1) for ln in (root / "etc/pgw/endpoint.env").read_text().splitlines() if "=" in ln)
        assert settings["PGW_SERVE_FRONT_DOOR"] == kind
        assert not [k for k in settings if "PROXY" in k or "HOPS" in k]
        unit = (root / "etc/systemd/system/pgw-endpoint.service").read_text()
        start = next(ln for ln in unit.splitlines() if ln.startswith("ExecStart="))
        assert ("--origin-secret-file /run/pgw-endpoint/origin-secret".replace("/run", f"{root}/run") in start) is (
            kind == "cloudfront")
        # what the service makes of exactly these settings
        secret_file = None
        if kind == "cloudfront":
            fetch = f"ExecStartPre=+{root}/usr/local/sbin/pgw-fetch-key secretsmanager:{arn} origin-secret us-east-2"
            assert fetch in unit
            refresh = (root / "etc/systemd/system/pgw-token-refresh.service").read_text()
            assert fetch.replace("ExecStartPre=+", "ExecStart=") in refresh  # read again every minute
            assert "systemctl enable --now pgw-token-refresh.timer" in calls
            secret_file = tmp_path / "secret"
            secret_file.write_text("s" * 43)
        guard = _serve_guard(None, {}, front_door=settings["PGW_SERVE_FRONT_DOOR"], origin_secret_file=secret_file)
        assert (guard.front_door.kind, guard.front_door.hops) == (door, hops)
        forged = {"X-Forwarded-For": "6.6.6.6", "X-Forwarded-Proto": "https", "CloudFront-Forwarded-Proto": "https"}
        seen = guard.front_door.arrival(forged, "10.0.0.5")
        assert seen.client == "10.0.0.5" and seen.scheme == ("https" if kind == "tls" else "")
    # a public stack whose servers did not get the secret must not start as if CloudFront could be believed
    rc, out, calls, _ = _stub_run(tmp_path / "nosecret", {**base, "PGW_FRONT_DOOR": "cloudfront"}, preinstalled=True)
    assert rc == 1 and "needs PGW_ORIGIN_SECRET_SOURCE" in out and not any(c.startswith("systemctl") for c in calls)
    rc, out, _, _ = _stub_run(tmp_path / "typo", {**base, "PGW_FRONT_DOOR": "alb"}, preinstalled=True)
    assert rc == 1 and "PGW_FRONT_DOOR is direct, tls or cloudfront" in out


def test_the_gate_function_refuses_old_tls_and_addresses_off_the_allow_list(tpl: dict[str, Any], tmp_path: Path) -> None:
    gate = tpl["Resources"]["Gate"]["Properties"]
    assert gate["AutoPublish"] is True and gate["FunctionConfig"]["Runtime"] == "cloudfront-js-2.0"
    behavior = tpl["Resources"]["Distribution"]["Properties"]["DistributionConfig"]["DefaultCacheBehavior"]
    assert behavior["FunctionAssociations"] == [
        {"EventType": "viewer-request", "FunctionARN": {"Fn::GetAtt": "Gate.FunctionMetadata.FunctionARN"}}]
    code = gate["FunctionCode"]["Fn::Sub"]
    assert code.count("${") == 1 and "${AllowedCidr}" in code and "body" not in code.split("function handler")[1]
    assert len(code.encode()) < 10240  # CloudFront's limit for a function
    assert tpl["Resources"]["Distribution"]["Properties"]["DistributionConfig"]["IPV6Enabled"] == {
        "Fn::If": ["AllowListAtCloudFront", False, True]}
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    cases = [  # allow-list, caller address, TLS header, expected status (0: passed on)
        ("", "203.0.113.9", "TLSv1.3:TLS_AES_128_GCM_SHA256:fullHandshake", 0),
        ("", "2001:db8::1", "TLSv1.2:ECDHE-RSA-AES128-GCM-SHA256:connectionReused", 0),
        ("", "203.0.113.9", "TLSv1.1:ECDHE-RSA-AES128-SHA:fullHandshake", 403),
        ("", "203.0.113.9", "TLSv1:ECDHE-RSA-AES256-SHA:fullHandshake", 403),
        ("", "203.0.113.9", None, 0),
        ("198.51.100.7/32,203.0.113.0/24", "198.51.100.7", "TLSv1.3:x:y", 0),
        ("198.51.100.7/32,203.0.113.0/24", "203.0.113.255", "TLSv1.3:x:y", 0),
        ("198.51.100.7/32,203.0.113.0/24", "198.51.100.8", "TLSv1.3:x:y", 403),
        ("198.51.100.7/32,203.0.113.0/24", "203.0.114.0", "TLSv1.3:x:y", 403),
        ("198.51.100.7/32", "2001:db8::1", "TLSv1.3:x:y", 403),
        ("198.51.100.7/32", "198.51.100.7.1", "TLSv1.3:x:y", 403),
        ("128.0.0.0/8", "128.255.0.1", "TLSv1.3:x:y", 0),
        ("128.0.0.0/8", "129.0.0.1", "TLSv1.3:x:y", 403),
    ]
    for i, (allowed, ip, tls, want) in enumerate(cases):
        headers = {"authorization": {"value": "Bearer t"}} | ({"cloudfront-viewer-tls": {"value": tls}} if tls else {})
        event = {"viewer": {"ip": ip}, "request": {"method": "POST", "uri": "/v1/chat/completions", "headers": headers}}
        script = tmp_path / f"gate{i}.js"
        script.write_text(code.replace("${AllowedCidr}", allowed) + f"\nvar r = handler({json.dumps(event)});\n"
                          "console.log(JSON.stringify(r));\n", encoding="utf-8")
        r = subprocess.run([node, str(script)], capture_output=True, text=True, check=True)  # noqa: S603
        got = json.loads(r.stdout)
        if want:
            assert got["statusCode"] == want and "Bearer" not in r.stdout, (allowed, ip, tls)
        else:  # passed on unchanged, the Authorization header with it
            assert got == event["request"], (allowed, ip, tls)


@pytest.mark.skipif(shutil.which("bash") is None or not Path("/usr/bin/install").exists(), reason="needs bash")
def test_the_access_token_is_read_again_every_minute(tpl: dict[str, Any], tmp_path: Path) -> None:
    """Rotation without a restart: a timer runs the same fetch as the service's start; the service itself notices
    the changed file (tests/sdk/test_serve_guard.py)."""
    source = "secretsmanager:arn:aws:secretsmanager:us-east-2:111122223333:secret:s-access-token-ab12"
    env = {"PGW_KEY_SOURCE": "secretsmanager:k", "PGW_TOKEN_SOURCE": source, "PGW_PREINSTALLED": "1",
           "PGW_REGION": "us-east-2"}
    rc, out, calls, root = _stub_run(tmp_path / "a", env, preinstalled=True)
    assert rc == 0, out
    units = root / "etc/systemd/system"
    service = (units / "pgw-token-refresh.service").read_text()
    assert service == (f"[Service]\nType=oneshot\nExecStart={root}/usr/local/sbin/pgw-fetch-key {source} token "
                       "us-east-2\n\n")
    assert f"ExecStartPre=+{root}/usr/local/sbin/pgw-fetch-key {source} token us-east-2" in (
        units / "pgw-endpoint.service").read_text()  # the same command as at the service's start
    timer = (units / "pgw-token-refresh.timer").read_text()
    assert "OnUnitActiveSec=60\n" in timer and "OnBootSec=60\n" in timer and "WantedBy=timers.target" in timer
    assert calls.index("systemctl restart pgw-endpoint.service") < calls.index(
        "systemctl enable --now pgw-token-refresh.timer")
    assert "PGW_SERVE_FRONT_DOOR=direct" in (root / "etc/pgw/endpoint.env").read_text().splitlines()
    # without a token (and without an origin secret) there is nothing to refresh
    rc, out, calls, root = _stub_run(tmp_path / "b", {"PGW_KEY_SOURCE": "secretsmanager:k", "PGW_PREINSTALLED": "1",
                                                      "PGW_REGION": "us-east-2", "PGW_FRONT_DOOR": "tls"},
                                     preinstalled=True)
    assert rc == 0, out
    assert not (root / "etc/systemd/system/pgw-token-refresh.timer").exists()
    assert not any("pgw-token-refresh" in c for c in calls)
    # the script that fetches a secret never replaces the file with an empty answer
    fetch = (root / "usr/local/sbin/pgw-fetch-key").read_text()
    assert fetch.index('test -s "$out.new"') < fetch.index('mv -f "$out.new" "$out"') and "set -euo pipefail" in fetch
