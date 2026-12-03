"""Route tests of the developer platform (pgw.platform) against the in-memory fixture accounts."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from pgw.platform import PlatformSettings, mount_platform
from pgw.platform.app import COOKIE_NAME, SECURITY_HEADERS
from pgw.platform.client import RequestPage, RequestRecord
from pgw.platform.fixtures import FixtureAccounts

PAGES = ["/platform/", "/platform/quickstart", "/platform/keys", "/platform/keys/new", "/platform/models",
         "/platform/usage", "/platform/usage?by=key", "/platform/usage?by=model&range=90d", "/platform/usage?range=7d",
         "/platform/requests", "/platform/requests?status=error", "/platform/settings",
         "/platform/keys/key_prod01/revoke", "/platform/?range=90d"]


def make(accounts: Any = None, **settings: Any) -> TestClient:
    app = FastAPI()
    mount_platform(app, accounts if accounts is not None else FixtureAccounts(),
                   PlatformSettings(**settings))
    return TestClient(app, base_url="https://pgw.test")


def login(c: TestClient, token: str = "demo") -> TestClient:  # noqa: S107
    r = c.post("/platform/login", data={"token": token}, follow_redirects=False)
    assert r.status_code == 303, r.text
    return c


def csrf(c: TestClient, path: str = "/platform/keys") -> str:
    m = re.search(r'name="csrf" value="([^"]+)"', c.get(path).text)
    assert m
    return m.group(1)


@pytest.fixture
def client() -> TestClient:
    return login(make())


# ---- sign-in -------------------------------------------------------------------------------------------
def test_pages_need_a_session() -> None:
    c = make()
    for p in [*PAGES, "/platform/usage.csv"]:
        r = c.get(p, follow_redirects=False)
        assert r.status_code == 303 and r.headers["location"] == "/platform/login", p


def test_login_page_and_cookie_flags() -> None:
    c = make()
    r = c.get("/platform/login")
    assert r.status_code == 200 and "Sign in to PGW" in r.text and 'name="token"' in r.text
    r = c.post("/platform/login", data={"token": "demo"}, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/platform/"
    cookie = r.headers["set-cookie"]
    assert cookie.startswith(f"{COOKIE_NAME}=")
    for flag in ("HttpOnly", "Path=/platform", "SameSite=strict", "Secure"):
        assert flag.lower() in cookie.lower()
    assert c.get("/platform/login", follow_redirects=False).status_code == 303  # already signed in


def test_wrong_token_and_rate_limit() -> None:
    c = make()
    for _ in range(10):
        r = c.post("/platform/login", data={"token": "nope"})
        assert r.status_code == 401 and "not recognised" in r.text
    r = c.post("/platform/login", data={"token": "demo"})
    assert r.status_code == 429


def test_no_accounts_shows_not_configured() -> None:
    app = FastAPI()
    mount_platform(app, None, PlatformSettings())
    c = TestClient(app, base_url="https://pgw.test")
    r = c.get("/platform/login")
    assert "not configured" in r.text and 'name="token"' not in r.text
    assert c.post("/platform/login", data={"token": "demo"}).status_code == 403


def test_token_login_can_be_disabled() -> None:
    c = make(token_login=False)
    assert 'name="token"' not in c.get("/platform/login").text
    assert c.post("/platform/login", data={"token": "demo"}).status_code == 403


def test_cross_site_login_refused() -> None:
    c = make()
    r = c.post("/platform/login", data={"token": "demo"}, headers={"Sec-Fetch-Site": "cross-site"})
    assert r.status_code == 403
    r = c.post("/platform/login", data={"token": "demo"}, headers={"Origin": "https://evil.example"})
    assert r.status_code == 403


def test_logout(client: TestClient) -> None:
    tok = csrf(client)
    assert client.post("/platform/logout", data={"csrf": "wrong"}).status_code == 403
    r = client.post("/platform/logout", data={"csrf": tok}, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/platform/login"
    assert client.get("/platform/", follow_redirects=False).status_code == 303


# ---- pages ---------------------------------------------------------------------------------------------
def test_every_page_renders_with_security_headers(client: TestClient) -> None:
    for p in PAGES:
        r = client.get(p)
        assert r.status_code == 200, (p, r.text[:500])
        assert r.headers["cache-control"] == "no-store"
        for k, v in SECURITY_HEADERS.items():
            assert r.headers[k] == v
        html = r.text
        assert "<script>" not in html and "style=" not in html, p  # strict CSP: nothing inline
        assert not re.search(r'(src|href)="(https?:)?//', html), p  # no external resources
        assert 'class="shell"' in html and "Northwind Labs" in html


def test_overview_content(client: TestClient) -> None:
    html = client.get("/platform/").text
    for s in ("Requests", "Tokens", "Checked results", "Active keys", "Recent requests", "Top keys",
              "No content stored", "Encrypted on your server", "never hold the keys",
              "A cryptographic integrity check on every result",
              "Encrypted<span class=\"pill-sep\" aria-hidden=\"true\">·</span>checked client-side"):
        assert s in html


def _aws(region: str = "us-east-1", **settings: Any) -> TestClient:
    import dataclasses

    acc = FixtureAccounts()
    acc._org = dataclasses.replace(acc._org, region=region)
    return login(make(acc, **settings))


def test_quickstart_is_two_steps_and_everything_else_is_under_details(client: TestClient) -> None:
    html = client.get("/platform/quickstart").text
    top, details = html.split('<details class="qs-details" id="qs-details">', 1)  # closed by default
    # step 1: one copyable line, the region, the key; step 2: the smallest call
    cmd = top.split('id="qs-command">', 1)[1].split("</code>", 1)[0]
    assert cmd == "pip install pgw-sdk &amp;&amp; pgw setup" and 'data-copy="#qs-command"' in top
    assert 'id="qs-region">Run it on a server in <strong>eu-west</strong>, the same cloud region as this' in top
    assert "Run this on your server" in top and "Use it" in top and "asks for your API key" in top
    assert 'action="/platform/quickstart/key"' in top and "Create API key" in top
    first = top.split('id="qs-first">', 1)[1].split("</code>", 1)[0]
    assert first.startswith("from pgw import OpenAI") and "model=&quot;qwen2.5-7b-instruct&quot;" in first
    assert "PGW_API_KEY" not in top and "export " not in top  # nothing to export on the way to the first answer
    assert "pgw sdk serve" in top and 'base_url="http://127.0.0.1:8000/v1"' in top
    assert "callout" not in top  # no coloured callouts above the fold
    assert "--model" not in top and "--extra-index-url" not in top
    # everything else is kept, under Details
    for line in ("pip install pgw-sdk --extra-index-url https://download.pytorch.org/whl/cpu", "pgw doctor",
                 "export PGW_API_KEY=&#x27;pgw_live_…&#x27;", "pgw sdk doctor --online",
                 "pgw sdk netcheck", "pgw sdk prepare --model qwen2.5-7b-instruct ",
                 "same data center as our GPU service", "about a hundred round trips",
                 "Python 3.11 to 3.13", "16 vCPUs, 32 GB of memory and 30 GB of free disk",
                 # the default 7B's first use, as measured, and no one-time mask setup
                 "Measured on 2026-12-01", "904 mask slots in stock 2.3 minutes after a cold start", "no mask setup",
                 # the variant: an opt-in in the picker, with its first-use time stated
                 "Opt-in: <code>qwen2.5-7b-instruct-fast</code>", "on 2026-12-01", "not ready after 33 minutes",
                 "has not been timed against a live service",
                 # where the key is kept, and the secret-manager way
                 "~/.local/state/pgw/api-key", "pgw logout", "secret manager", "there is no <code>base_url</code>",
                 "the <code>pgw</code> project on PyPI is unrelated", "stream=True", "AsyncOpenAI",
                 "Encrypted before it leaves", "Every result checked", "Nothing stored", "--token-file"):
        assert line in details, line
    assert "20 to 30 minutes" not in html  # the old pks-v3 setup time of the standard schedule
    assert "model=&quot;qwen2.5-7b-instruct-fast&quot;" not in html  # never in the default page's code
    assert "pip install pgw\n" not in html and "pip install pgw<" not in html  # the unrelated PyPI project
    for block in ("qs-command", "qs-first", "qs-install", "qs-manual", "qs-full"):
        assert f'data-copy="#{block}"' in html


def test_quickstart_for_a_chosen_model_and_the_region(client: TestClient) -> None:
    """The model is a choice under Details; the one line names it only when it is not the default."""
    html = client.get("/platform/quickstart").text
    assert 'id="qs-model"' in html and "pgw setup --model qwen2.5-7b-instruct-fast" not in html
    assert 'value="qwen2.5-7b-instruct" selected' in html and 'value="qwen2.5-7b-instruct-fast">' in html
    picked = client.get("/platform/quickstart", params={"model": "qwen2.5-7b-instruct-fast"}).text
    assert 'id="qs-command">pip install pgw-sdk &amp;&amp; pgw setup --model qwen2.5-7b-instruct-fast</code>' in picked
    assert 'id="qs-details" open>' in picked  # the choice was made there: it stays open
    assert 'value="qwen2.5-7b-instruct-fast" selected' in picked
    assert "model=&quot;qwen2.5-7b-instruct-fast&quot;" in picked
    # opting in shows what it costs: the measured first-use time, and that the base model is the default
    for line in ("is an opt-in variant", "not ready after 33 minutes", "about 8 minutes",
                 "has not been timed against a live service", "works out of the box and is the default",
                 "pgw sdk prepare --model qwen2.5-7b-instruct-fast"):
        assert line in picked, line
    # a model the provider does not serve is ignored (never echoed into the page)
    odd = client.get("/platform/quickstart", params={"model": "<script>x</script>"}).text
    assert "<script>x" not in odd and 'id="qs-command">pip install pgw-sdk &amp;&amp; pgw setup</code>' in odd


def test_quickstart_creates_a_key_inline_once(client: TestClient) -> None:
    token = csrf(client, "/platform/quickstart")
    r = client.post("/platform/quickstart/key", data={"csrf": token, "path": "have"})
    assert r.status_code == 200 and r.headers["cache-control"] == "no-store"
    m = re.search(r'<code class="secret-value mono" id="qs-key">(pgw_live_[A-Z0-9]+)</code>', r.text)
    assert m and 'data-copy="#qs-key"' in r.text and "it is shown once" in r.text
    assert "Create API key" not in r.text  # the button made way for the key
    secret = m.group(1)
    assert r.text.count(secret) == 1
    keys = client.get("/platform/keys").text
    assert "quickstart-20" in keys and secret not in keys  # listed by name, never shown again
    assert secret not in client.get("/platform/quickstart").text
    # the same guards as the Keys page: CSRF token, same origin, admins only
    assert client.post("/platform/quickstart/key", data={"csrf": "nope"}).status_code == 403
    assert client.post("/platform/quickstart/key", data={"csrf": token},
                       headers={"sec-fetch-site": "cross-site"}).status_code == 403
    assert client.get("/platform/quickstart/key", follow_redirects=False).status_code in (404, 405)
    viewer = login(make(), "demo-viewer")
    page = viewer.get("/platform/quickstart").text
    assert "Ask an admin of your organisation for one." in page and "/quickstart/key" not in page
    assert viewer.post("/platform/quickstart/key", data={"csrf": csrf(viewer, "/platform/settings")}).status_code == 403


URL = "https://pgw-templates.s3.us-east-2.amazonaws.com/pgw-customer.yaml"
WHEEL = "https://pgw-releases.s3.us-east-2.amazonaws.com/pgw_sdk-0.1.0-cp311-abi3-manylinux_2_28_x86_64.whl"
SHA = "ab" * 32
LAUNCH = {"customer_template_url": URL, "service_zone_id": "use2-az2", "package_url": WHEEL, "package_sha256": SHA,
          "package_version": "0.1.0", "provider_cidr": "203.0.113.7/32"}


def test_quickstart_need_a_server_launches_the_aws_template() -> None:
    from urllib.parse import parse_qs

    html = _aws("us-east-2", **LAUNCH).get("/platform/quickstart").text
    assert "I have a server" in html and "I need a server" in html
    m = re.search(r'id="qs-launch" href="([^"]+)"', html)
    assert m
    link = m.group(1).replace("&amp;", "&")
    assert link.startswith("https://console.aws.amazon.com/cloudformation/home?region=us-east-2#/stacks/quickcreate?")
    q = parse_qs(link.split("quickcreate?", 1)[1])
    assert q == {"templateURL": [URL], "stackName": ["pgw-ep-endpoint"], "param_ServiceZoneId": ["use2-az2"],
                 "param_Model": ["default"], "param_ProviderCidr": ["203.0.113.7/32"],
                 "param_PackageVersion": ["0.1.0"], "param_PackageUrl": [WHEEL], "param_PackageSha256": [SHA]}
    # the key is typed into the form, never in a link; the endpoint's access token neither (AWS would ignore it)
    assert "pgw_live" not in link and "ApiKey" not in link and "AccessToken" not in link
    assert 'rel="noopener noreferrer"' in html and "Launch in AWS" in html
    need = html.split('id="qs-need">', 1)[1].split("<details", 1)[0]
    for s in ("Creates, in your own AWS account: one 32-CPU server next to our GPUs, an internal address for it, "
              "and your API key as a secret in your Secrets Manager. We get no access.",
              "about $1.50 an hour for the server (on-demand c8i.8xlarge in us-east-2 on 2026-12-01; check your "
              "region)", "data transfer", "an empty field for your API key", "from openai import OpenAI",
              "client = OpenAI()", "EndpointUrl", "AccessTokenConsole", "OPENAI_BASE_URL", "OPENAI_API_KEY",
              'eval "$(aws cloudformation describe-stacks --region us-east-2 --stack-name pgw-ep-endpoint --query '
              "\"Stacks[0].Outputs[?OutputKey=='Connect'].OutputValue\" --output text)\""):
        assert s in need.replace("&quot;", '"').replace("&#x27;", "'"), s
    assert "ACCESS_TOKEN" not in need and "this conversation" not in html  # nothing to paste by hand; no test narrative
    # the launch as a drawing (key, AWS form, Outputs), the key before the button, and what to do when it fails
    assert need.count('<figure class="dgm dgm-launch">') == 1 and "CREATE_COMPLETE" in need
    assert need.index("Create API key") < need.index('id="qs-launch"') < need.index("Events tab")
    assert "Requests inside your network are plain HTTP unless you add a certificate." in need
    assert html.count("not had an independent security review") == 1  # once, below the card, always visible
    assert html.index('id="review-status"') > html.index("</details>")
    assert "on a machine inside your network (the endpoint has a private address)" in need
    # the operator presets the public choice: the link carries it, and the first call is "from anywhere"
    public = _aws("us-east-2", **LAUNCH, launch_params="Access=public").get("/platform/quickstart").text
    link2 = re.search(r'id="qs-launch" href="([^"]+)"', public).group(1).replace("&amp;", "&")  # type: ignore[union-attr]
    assert parse_qs(link2.split("quickcreate?", 1)[1])["param_Access"] == ["public"]
    need2 = public.split('id="qs-need">', 1)[1].split("<details", 1)[0]
    assert "an https address that works from anywhere (at Amazon CloudFront in your account" in need2
    assert "from anywhere (the endpoint has an https address; the access token protects it)" in need2
    assert "inside your network (the endpoint has a private address)" not in need2 and "internal address" not in need2
    assert "From CloudFront to your server the request is plain HTTP inside your VPC." in need2
    assert public.count('<figure class="dgm dgm-public">') == 1  # the three hops, under Details
    assert "not launched" not in html.lower() and "never been launched" not in html.lower()
    # every parameter the link fills in exists in the template, none of them is secret, and the name is allowed
    import yaml

    text = (Path(__file__).resolve().parents[2] / "deploy/aws/customer/pgw-customer.yaml").read_text()
    params = yaml.load(text.split("\nRules:", 1)[0].split("\nParameters:", 1)[1], Loader=yaml.BaseLoader)  # noqa: S506
    for k, v in q.items():
        if k.startswith("param_"):
            spec = params[k[6:]]
            assert "NoEcho" not in spec, k
            assert "AllowedPattern" not in spec or re.fullmatch(spec["AllowedPattern"], v[0]), (k, v)
            assert "AllowedValues" not in spec or v[0] in spec["AllowedValues"], (k, v)
    assert params["ApiKey"]["NoEcho"] == "true" and q["stackName"][0].startswith("pgw-ep-")
    # a model chosen on the page that the template knows is passed on; the default one stays "default"
    # (the fixture serves no such model besides the default 7B, so the rule is checked directly)
    from pgw.platform.pages import QuickstartConfig, aws_launch_url

    cfg = QuickstartConfig(template_url=URL, zone_id="use2-az2", package_version="0.1.0")  # on the package index
    assert cfg.can_launch and cfg.package == "pgw-sdk"
    u = aws_launch_url(cfg, "us-east-2", "qwen2.5-32b-instruct", "qwen2.5-7b-instruct")
    assert u and "param_Model=qwen2.5-32b-instruct" in u and "PackageUrl" not in u
    u = aws_launch_url(cfg, "us-east-2", "qwen2.5-7b-instruct-fast", "qwen2.5-7b-instruct")
    assert u and "param_Model=default" in u  # not a model the template takes
    assert aws_launch_url(cfg, "eu-west", "m", "m") is None
    # a key created from the AWS tab comes back on that tab, next to the step that asks for it
    c = _aws("us-east-2", **LAUNCH)
    r = c.post("/platform/quickstart/key", data={"csrf": csrf(c, "/platform/quickstart"), "path": "need"})
    assert r.status_code == 200 and 'id="qs-key-aws">pgw_live_' in r.text and 'id="qs-tab-need" checked' in r.text
    assert "Paste it into the ApiKey field of the AWS form." in r.text
    # the button is the provider's switch: without the template address, the zone or the package source there is
    # none (never a button that cannot work); the template stays a download under Details
    for missing in ("customer_template_url", "service_zone_id", "package_sha256"):
        part = {k: v for k, v in LAUNCH.items() if k != missing}
        if missing == "package_sha256":
            part.pop("package_version")
        plain = _aws("us-east-2", **part).get("/platform/quickstart").text
        top, details = plain.split('<details class="qs-details"', 1)
        assert "console.aws.amazon.com" not in plain and "Launch in AWS" not in plain, missing
        assert "One Linux server in <strong>us-east-2</strong>" in top and 'id="qs-command-need"' in top
        assert 'href="/platform/customer-template.yaml"' in details and "customer-template" not in top
        assert "We get no role, login or data access" in details and "$1.50 an hour" in details
    # a region that is not an AWS region: nothing about AWS at all
    other = login(make(**LAUNCH)).get("/platform/quickstart").text
    assert "console.aws.amazon.com" not in other and "customer-template.yaml" not in other
    assert "One Linux server in <strong>eu-west</strong>" in other and 'id="qs-command-need"' in other


def test_quickstart_install_line_comes_from_the_providers_package_settings() -> None:
    """While the package is not on the public index, the provider names the release file: still one line."""
    html = _aws("us-east-2", package_url=WHEEL, package_sha256=SHA).get("/platform/quickstart").text
    top, details = html.split('<details class="qs-details"', 1)
    cmd = top.split('id="qs-command">', 1)[1].split("</code>", 1)[0]
    assert cmd == f"pip install {WHEEL} &amp;&amp; pgw setup" and "\n" not in cmd
    assert "pip install pgw-sdk " not in html
    assert f"pip install {WHEEL} --extra-index-url https://download.pytorch.org/whl/cpu" in details
    assert f'id="qs-sha256">{SHA}</code>' in details and "manylinux_2_28_x86_64" in details
    picked = _aws("us-east-2", package_url=WHEEL).get(
        "/platform/quickstart", params={"model": "qwen2.5-7b-instruct-fast"}).text
    assert f'id="qs-command">pip install {WHEEL} &amp;&amp; pgw setup --model qwen2.5-7b-instruct-fast<' in picked
    # the settings are checked at start: a wrong value is a configuration error, not a broken page
    for bad in ({"package_url": "http://example.test/a.whl"}, {"package_url": "https://example.test/a.tar.gz"},
                {"package_sha256": SHA}, {"package_url": WHEEL, "package_sha256": "xyz"},
                {"service_zone_id": "us-east-2b"}, {"customer_template_url": "http://example.test/t.yaml"},
                {"provider_cidr": "example.test"}, {"package_version": "latest; rm -rf"},
                {"package_url": WHEEL + " && curl evil"}):
        with pytest.raises(Exception, match=r"must be|needs"):
            make(**bad)


def test_customer_template_is_served_and_is_the_deploy_template() -> None:
    c = make()
    r = c.get("/platform/customer-template.yaml")  # public: it holds no secret
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/yaml")
    assert r.headers["cache-control"] == "public, max-age=300" and "pgw-customer.yaml" in r.headers[
        "content-disposition"]
    src = Path(__file__).resolve().parents[2] / "deploy" / "aws" / "customer" / "pgw-customer.yaml"
    assert r.content == src.read_bytes()  # the packaged copy is the template of deploy/aws/customer
    assert not re.search(r"pgw_(live|test)_[A-Za-z0-9]", r.text)


def test_quickstart_model_follows_the_catalogue() -> None:
    from pgw.platform.client import ModelInfo
    from pgw.platform.pages import quickstart_model

    def m(i: str, status: str = "available") -> ModelInfo:
        return ModelInfo.parse({"id": i, "name": i, "status": status})

    # the base 7B is the default, whatever the catalogue's order; its variant never is next to another model
    assert quickstart_model([m("qwen2.5-0.5b-instruct"), m("qwen2.5-7b-instruct-fast"),
                             m("qwen2.5-7b-instruct")]) == "qwen2.5-7b-instruct"
    assert quickstart_model([m("qwen2.5-0.5b-instruct"), m("qwen2.5-7b-instruct")]) == "qwen2.5-7b-instruct"
    assert quickstart_model([m("qwen2.5-7b-instruct-fast"), m("qwen2.5-3b-instruct")]) == "qwen2.5-3b-instruct"
    assert quickstart_model([m("qwen2.5-7b-instruct", "unavailable"), m("qwen2.5-7b-instruct-fast"),
                             m("qwen2.5-3b-instruct")]) == "qwen2.5-3b-instruct"
    assert quickstart_model([m("qwen2.5-7b-instruct-fast")]) == "qwen2.5-7b-instruct-fast"  # the only one served
    assert quickstart_model([]) == "qwen2.5-7b-instruct"


def test_login_page_says_where_the_token_comes_from() -> None:
    html = make().get("/platform/login").text
    assert "pgwa-…" in html and "your PGW contact" in html and 'aria-describedby="token-hint"' in html


def test_models_page(client: TestClient) -> None:
    html = client.get("/platform/models").text
    for m in ("qwen2.5-0.5b-instruct", "qwen2.5-1.5b-instruct", "qwen2.5-3b-instruct", "qwen2.5-7b-instruct"):
        assert m in html
    assert "Available" in html


def test_usage_groupings_and_csv(client: TestClient) -> None:
    assert "Production backend" in client.get("/platform/usage?by=key").text
    assert "qwen2.5-7b-instruct" in client.get("/platform/usage?by=model").text
    assert client.get("/platform/usage?by=bogus&range=bogus").status_code == 200
    r = client.get("/platform/usage.csv?range=7d")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv")
    assert "attachment" in r.headers["content-disposition"]
    lines = r.text.strip().splitlines()
    assert lines[0].startswith("day,key_id,key_name,model,requests")
    assert len(lines) > 7


def test_request_log_shows_privacy_and_timing(client: TestClient) -> None:
    html = client.get("/platform/requests").text
    assert html.count('class="pill pill-ok"') >= 40
    assert "TTFT" in html and "Latency" in html
    m = re.search(r'href="(/platform/requests\?before=[^"]+)"', html)
    assert m, "pager link"
    assert client.get(m.group(1).replace("&amp;", "&")).status_code == 200
    errs = client.get("/platform/requests?status=error").text
    assert "pill-ok" not in errs and "not completed" in errs


# ---- keys ----------------------------------------------------------------------------------------------
def test_create_key_shows_the_secret_once(client: TestClient) -> None:
    tok = csrf(client)
    r = client.post("/platform/keys", data={"csrf": tok, "name": "Data pipeline", "env": "live",
                                            "models": ["qwen2.5-7b-instruct"]})
    assert r.status_code == 200 and r.headers["cache-control"] == "no-store"
    m = re.search(r'id="new-key">(pgw_live_[A-Z2-7]+)<', r.text)
    assert m, "secret revealed"
    secret = m.group(1)
    listing = client.get("/platform/keys").text
    assert "Data pipeline" in listing and secret not in listing
    assert secret[-4:] in listing  # display prefix only


def test_create_key_validation(client: TestClient) -> None:
    tok = csrf(client)
    for data in ({"name": ""}, {"name": "x" * 65}, {"name": "ok", "env": "prod"},
                 {"name": "ok", "models": ["gpt-4"]}, {"name": "bad\x07name"}):
        r = client.post("/platform/keys", data={"csrf": tok, **data})
        assert r.status_code == 400, data
        assert 'id="new-key"' not in r.text


def test_mutations_need_csrf(client: TestClient) -> None:
    assert client.post("/platform/keys", data={"name": "x"}).status_code == 403
    assert client.post("/platform/keys/key_prod01/revoke", data={"csrf": "bad"}).status_code == 403
    tok = csrf(client)
    r = client.post("/platform/keys", data={"csrf": tok, "name": "x"}, headers={"Sec-Fetch-Site": "cross-site"})
    assert r.status_code == 403


def test_revoke_key(client: TestClient) -> None:
    tok = csrf(client)
    assert "Revoke key" in client.get("/platform/keys/key_supp02/revoke").text
    r = client.post("/platform/keys/key_supp02/revoke", data={"csrf": tok}, follow_redirects=False)
    assert r.status_code == 303 and "revoked=1" in r.headers["location"]
    html = client.get("/platform/keys?revoked=1").text
    assert "Key revoked." in html
    row = html[html.index("Support assistant") - 200: html.index("Support assistant") + 1500]
    assert "Revoked" in row
    assert client.post("/platform/keys/nope!/revoke", data={"csrf": tok}).status_code == 404
    assert client.post("/platform/keys/key_missing/revoke", data={"csrf": tok}).status_code == 404


def test_viewer_is_read_only() -> None:
    c = login(make(), "demo-viewer")
    html = c.get("/platform/keys").text
    assert "Create key" not in html and ">Revoke<" not in html and "Viewer" in html
    tok = csrf(c)
    assert c.get("/platform/keys/new").status_code == 403
    assert c.post("/platform/keys", data={"csrf": tok, "name": "x"}).status_code == 403
    assert c.post("/platform/keys/key_prod01/revoke", data={"csrf": tok}).status_code == 403


def test_key_names_are_escaped(client: TestClient) -> None:
    tok = csrf(client)
    r = client.post("/platform/keys", data={"csrf": tok, "name": "<script>alert(1)</script>", "env": "test"})
    assert r.status_code == 200
    assert "<script>alert" not in r.text and "&lt;script&gt;alert(1)&lt;/script&gt;" in r.text


# ---- privacy: no content ever reaches a page ---------------------------------------------------------------
@dataclass
class LeakyAccounts(FixtureAccounts):
    """An accounts implementation that (wrongly) returns content in request records."""

    raw: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        FixtureAccounts.__init__(self)

    def requests(self, org_id: str, **kw: Any) -> RequestPage:
        recs = [RequestRecord.parse({"id": "req_1", "ts": self.clock() - 60, "key_id": "key_prod01",
                                     "model": "qwen2.5-7b-instruct", "status": "ok", "verified": True,
                                     "prompt": "TOP-SECRET-PROMPT", "completion": "TOP-SECRET-ANSWER",
                                     "messages": [{"role": "user", "content": "TOP-SECRET-MSG"}],
                                     "error_code": "TOP SECRET MESSAGE", "latency_ms": 12.5})]
        return RequestPage(recs)


def test_request_content_is_never_rendered() -> None:
    c = login(make(LeakyAccounts()))
    for p in ("/platform/requests", "/platform/"):
        html = c.get(p).text
        assert "TOP-SECRET" not in html and "TOP SECRET" not in html
        assert "req_1" in html or p == "/platform/"


def test_request_record_has_no_content_fields() -> None:
    names = set(RequestRecord.__dataclass_fields__)
    assert not names & {"prompt", "completion", "messages", "content", "input", "output", "response"}


def test_org_comes_from_the_session_only() -> None:
    class OtherOrg(FixtureAccounts):
        def authenticate(self, token: str) -> Any:
            p = super().authenticate(token)
            return None if p is None else type(p)("org_other", p.role, p.name, p.email)

    c = login(make(OtherOrg()))
    assert c.get("/platform/keys").status_code == 404  # the fixture only knows its own organisation


# ---- static --------------------------------------------------------------------------------------------
def test_assets() -> None:
    c = make()
    for a, ctype in (("pgw.css", "text/css"), ("platform.css", "text/css"), ("platform.js", "text/javascript"),
                     ("theme.js", "text/javascript"), ("favicon.svg", "image/svg+xml"),
                     ("fonts/ibm-plex-sans-latin-wght-normal.woff2", "font/woff2"),
                     ("fonts/ibm-plex-mono-latin-400-normal.woff2", "font/woff2")):
        r = c.get(f"/platform/assets/{a}")
        assert r.status_code == 200 and r.headers["content-type"].startswith(ctype), a
        assert r.headers["cache-control"] == "no-cache"
    assert c.get("/platform/assets/../app.py").status_code == 404
    assert c.get("/platform/assets/nope.css").status_code == 404


def test_design_system_is_self_contained() -> None:
    root = Path(__file__).resolve().parents[2] / "src/pgw"
    css = (root / "design/pgw.css").read_text()
    for u in re.findall(r"url\(([^)]+)\)", css):
        assert not re.match(r"[\"']?(https?:)?//", u), u
        assert (root / "design" / u.strip("\"'")).is_file(), u
    assert "@import" not in css
    for f in (root / "platform/static").iterdir():
        assert "http://" not in f.read_text(errors="ignore").replace("http://www.w3.org", "")


def test_sso_flow() -> None:
    from pgw.console.oidc import OIDCIdentity

    class FakeOIDC:
        label = "Okta"

        class pending:  # noqa: N801
            ttl_s = 600

        async def start(self) -> tuple[str, str]:
            return "https://idp.example/authorize?x=1", "binding123"

        async def finish(self, **kw: Any) -> OIDCIdentity:
            assert kw["binding"] == "binding123"
            return OIDCIdentity(role="admin", sub="u1", email="lee@northwind.example", name="Lee")

    app = FastAPI()
    mount_platform(app, FixtureAccounts(), PlatformSettings(), oidc=FakeOIDC())
    c = TestClient(app, base_url="https://pgw.test")
    assert "Continue with Okta" in c.get("/platform/login").text
    r = c.get("/platform/sso/start", follow_redirects=False)
    assert r.status_code == 302 and r.headers["location"].startswith("https://idp.example/")
    r = c.get("/platform/sso/callback?code=c&state=s", follow_redirects=False)
    assert r.status_code == 303
    html = c.get("/platform/settings").text
    assert "Single sign-on" in html and "lee@northwind.example" in html


class MeteredOnly(FixtureAccounts):
    """What the provider's accounts service meters today: tokens and trips per key, model and day; no request
    log, no request counts or verification (those happen in the client library)."""

    def usage(self, org_id: str, *, since: str, until: str) -> list[Any]:
        from dataclasses import replace

        return [replace(r, requests=None, prompt_tokens=None, completion_tokens=None, verified=None,
                        total_tokens=r.tokens, trips=r.requests * 3) for r in super().usage(org_id, since=since,
                                                                                            until=until)]

    def requests(self, org_id: str, **kw: Any) -> RequestPage:
        from pgw.platform.client import AccountsError

        raise AccountsError("no request log", kind="unsupported")


def test_pages_degrade_without_request_metering() -> None:
    c = login(make(MeteredOnly()))
    for p in PAGES:
        assert c.get(p).status_code == 200, p
    html = c.get("/platform/requests").text
    assert "Request log not available" in html
    ov = c.get("/platform/").text
    assert "Counted by the client library" in ov and "Tokens per day" in ov and "Request log not available" in ov
    us = c.get("/platform/usage").text
    assert "Compute round trips" in us and "Tokens by model" in us
    csv = c.get("/platform/usage.csv").text.splitlines()
    assert csv[1].split(",")[4] == ""  # requests unknown, not zero


def test_settings_shows_the_audit_log(client: TestClient) -> None:
    tok = csrf(client)
    client.post("/platform/keys/key_supp02/revoke", data={"csrf": tok})
    html = client.get("/platform/settings").text
    assert "Audit log" in html and "Key revoked" in html and "Enrollment refused" in html
