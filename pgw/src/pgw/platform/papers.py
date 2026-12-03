# HTML templates and long-form text: long lines are intended.
# ruff: noqa: E501
"""The platform's papers: long-form pages rendered by the platform itself (static, no customer data).

Three papers, written from the repository's own documents and only what they support:

* ``security``: ``docs/sdk/security.md``, ``concepts.md``, ``reliability.md``, ``managed-endpoint.md``, ``SPEC.md`` 3;
* ``performance``: ``STATUS.md`` (2026-12-01 sections) and ``benchmarks/results/aws/20261201-*/README.md``;
* ``deployment``: ``docs/sdk/managed-endpoint.md``, ``quickstart.md``, ``onboarding.md``, ``concepts.md``.

Every measured figure of the performance paper is written with :func:`fig`, which records the source file it was
copied from; ``tests/platform/test_papers.py`` checks that each figure is in that file verbatim and that the paper
has no decimal number outside such a figure. The same test refuses wording the papers must never use. A paper
prints as a document (``static/platform.css`` section 10): the footer text there carries each paper's version and
date, and the test keeps them equal to the values here.
"""

from __future__ import annotations

from dataclasses import dataclass

from pgw.platform import diagrams
from pgw.platform.ui import WORDMARK, e, icon

__all__ = ["FIGURES", "PAPERS", "Paper", "Section", "by_slug", "fig", "index_page", "links", "render"]

STATUS = "STATUS.md"
B32 = "benchmarks/results/aws/20261201-32b/README.md"
B7 = "benchmarks/results/aws/20261201-useast2-7b/README.md"
CONCEPTS = "docs/sdk/concepts.md"
ENDPOINT = "docs/sdk/managed-endpoint.md"

#: Every figure quoted with :func:`fig`: ``(text, source file)``.
FIGURES: list[tuple[str, str]] = []


def fig(text: str, source: str) -> str:
    """A figure copied verbatim from ``source`` (a path under ``pgw/``)."""
    FIGURES.append((text, source))
    return f'<span class="fig">{e(text)}</span>'


@dataclass(frozen=True)
class Section:
    id: str
    title: str
    html: str


@dataclass(frozen=True)
class Paper:
    slug: str
    title: str
    subtitle: str
    teaser: str
    date: str
    version: str
    summary: str
    notice: str
    sections: tuple[Section, ...]
    glossary: tuple[tuple[str, str], ...]
    not_claimed: tuple[str, ...]
    sources: tuple[str, ...]


def _table(head: tuple[str, ...], rows: tuple[tuple[str, ...], ...], caption: str = "") -> str:
    th = "".join(f'<th scope="col">{h}</th>' for h in head)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    cap = f"<caption>{caption}</caption>" if caption else ""
    return f'<div class="table-wrap"><table class="paper-table">{cap}<thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


def _note(html: str) -> str:
    return f'<div class="paper-note">{html}</div>'


def _figure(svg: str) -> str:
    return f'<div class="paper-fig">{svg}</div>'


#: Where the managed endpoint stands (``STATUS.md``, 2026-12-02 section, and the launches made since).
_ENDPOINT_STATUS = ("<strong>Status.</strong> The private endpoint has been launched in a real AWS account three "
                    "times. The public option has been launched once. A launch in an AWS account other than the one "
                    "our service runs in has not been tested yet. Not rehearsed on a launched stack: rotating the "
                    "access token, replacing a failed server, a rolling update.")

_NO_REVIEW = ("<strong>No independent security review yet.</strong> The protocol and its implementation have had "
              "internal reviews only. No external audit has been completed. Read every property in this paper as a "
              "design property with the assumptions stated next to it.")

# =====================================================================================================
# (i) Encryption and security
# =====================================================================================================
SECURITY = Paper(
    slug="security",
    title="Encryption and security",
    subtitle="How PGW encrypts your data, what that protects, what it does not, and what has not been reviewed",
    teaser="The encryption, the threat model, what we learn and what we do not, and the review status.",
    date="2026-12-03",
    version="1.1",
    summary=("PGW is encrypted inference for open-weight language models: our GPUs compute on encrypted data. A "
             "client library in your process encrypts every value with a fresh one-time mask before it leaves, "
             "keeps the masks, which are the keys, and runs a cryptographic integrity check on every result before "
             "it decrypts it. This paper states who is trusted with what, what we still learn (how long your "
             "requests are and when they happen), how the encryption and the integrity check work in outline and "
             "on which assumptions each part rests, where keys and tokens are kept, and the limits of the design "
             "and of its review."),
    notice=_NO_REVIEW,
    sections=(
        Section("parties", "Parties and trust",
                "<p>There are three parties. The design trusts only the first.</p>"
                + _table(("Party", "Holds", "Assumption"), (
                    ("Your process and machine", "Everything: prompts and answers in plain text, the one-time masks (the encryption keys) and your credentials",
                     "You control it. If it is compromised, PGW cannot protect the data."),
                    ("Our compute service and GPUs", "Encrypted (masked) values, encrypted mask material where a mask scheme uses it, usage metadata",
                     "Untrusted. It may be curious or actively malicious."),
                    ("The network", "TLS-encrypted traffic", "Untrusted."),
                ))
                + "<p>The model weights are public open weights. Keeping them secret is not a goal.</p>"
                "<p>Two kinds of encryption appear in this paper, and they are not the same thing. <strong>The "
                "product's encryption</strong> is applied by the client library to the data our GPUs compute on "
                "(section 4). <strong>Transport encryption</strong> is TLS, the standard protection of a network "
                "connection. TLS ends at our service. The product's encryption does not: what our service receives "
                "inside the TLS connection is still encrypted, and we do not hold the keys.</p>"),
        Section("where", "What runs where",
                _figure(diagrams.request_flow())
                + "<p>In your process, on CPU and in plain text: the tokenizer and chat template, the embedding lookup, "
                "attention, normalisation and sampling; the encryption of every value sent to us with a one-time mask, "
                "and the decryption of every result; the cryptographic integrity check of every result; and "
                "background threads that prepare one-time masks ahead of use.</p>"
                "<p>On our side: the large matrix products, on encrypted data. With some mask schemes we also help to "
                "generate masks, on encrypted data. We store no prompts or answers because we never receive them.</p>"
                "<p>Your process needs no GPU. With the managed endpoint (section 8) that process is a server in "
                "your own cloud account, and your applications call it.</p>"),
        Section("learn", "What we learn and what we do not",
                _figure(diagrams.visibility())
                + _table(("Data", "Readable by you", "Readable by us"), (
                    ("Prompts, system prompts, conversation history", "yes", "no"),
                    ("Generated text, token ids, logits, log-probabilities", "yes", "no"),
                    ("Intermediate values of the model", "yes", "no (encrypted with one-time masks)"),
                    ("Your one-time masks (the encryption keys) and the secrets they are derived from", "yes", "no"),
                    ("Which model you use, how many tokens, when", "yes", "<strong>yes</strong>"),
                    ("Request timing and sizes on the network", "yes", "<strong>yes</strong>"),
                ))
                + "<p>The last two rows are metadata, and PGW does not hide them in this release. We see that a request "
                "happened, for which model, its length in tokens and its timing. We keep usage records for billing "
                "and capacity. Padding and dummy traffic are planned and are not in this release.</p>"
                "<p>Three features reveal a little more, and no content. With conversation reuse (the prefix "
                "cache: off by default in the library, on by default on an endpoint that serves the chat), a request "
                "sends only its new tokens' rows, so we can tell that a request began with the same tokens as an earlier request of your server in the last ten minutes (the usual case: the next turn of a conversation; also a regenerated or edited turn, or a new conversation that starts with the same instructions and document), how many of its tokens were "
                "new, and roughly how long its context is. With region routing and usage reports on, the library "
                "sends one content-free demand record per model and hour. An endpoint that serves the chat tells us "
                "the address of its chat, its name, its model and whether it is ready, so that this platform's Chat "
                "page can list it; you can turn that off (<code>ListOnPlatform=no</code>, "
                "<code>--no-register</code>).</p>"),
        Section("masking", "How the encryption works, in outline",
                "<p>The costly part of inference is multiplying the model's intermediate values by large weight "
                "matrices. That part runs on our GPU, on encrypted data. Before a value <em>x</em> leaves your "
                "process, the library encrypts it with a one-time mask: it adds a fresh random value <em>r</em> to "
                "it, in a ring of integers, and sends <em>x</em> + <em>r</em>. This is one-time-pad encryption over "
                "a ring. The mask <em>r</em> is the key. The GPU multiplies the encrypted value by the public "
                "weights. Your process decrypts the result by subtracting the mask's share from it. In the rest of "
                "this paper, <em>mask</em> is the precise term for that one-time key, and <em>masked</em> means "
                "encrypted with it.</p>"
                "<p>The property rests on three conditions:</p>"
                "<ul><li>Each mask is uniformly random and secret.</li>"
                "<li>Each mask is used exactly once. The library refuses reuse and treats an attempt as a security "
                "incident (<code>mask_reuse</code>). A request that stops for any reason discards the masks it "
                "reserved and did not use.</li>"
                "<li>Masks never reach our service in readable form. With the default scheme (<code>plain</code>) the "
                "keys never leave your server: no message of the protocol carries them. With the provider-assisted "
                "schemes in the table below, mask material passes through our service only under lattice-based "
                "encryption keyed in your process.</li></ul>"
                "<p>Under those conditions a masked value is statistically independent of your data: this is the "
                "one-time pad argument, and for truly uniform masks it is information-theoretic. As deployed, masks "
                "are derived from seeds with HKDF-SHA-256 and ChaCha20, so the property is computational at the "
                "level of that generator. With a provider-assisted scheme it rests in addition on that scheme's "
                "lattice assumption.</p>"
                "<p>How masks are made is a setting (<code>mask_scheme</code>):</p>"
                + _table(("Scheme", "How masks are made", "Assumption and status"), (
                    ("<code>plain</code> (the default on the standard schedule)",
                     "On your machine, from the public weights, without our help",
                     "No lattice assumption. The keys never leave your server"),
                    ("<code>pks-v3</code> (the default on the fused schedule; opt-in elsewhere)",
                     "Encrypted with a compact ring-LWE scheme; our GPU computes on ciphertexts; your process decrypts and self-checks",
                     "Computational: hardness of ring learning-with-errors. <strong>Pending external review</strong>"),
                    ("<code>mlwe</code>", "Encrypted with module-LWE",
                     "Computational: hardness of module learning-with-errors. No external audit yet"),
                ))
                + "<p>An outbound monitor in the library checks that what is about to be sent looks uniformly random "
                "and stops the request if it does not.</p>"),
        Section("checking", "The cryptographic integrity check",
                "<p>A malicious service could return a wrong product. Every product our GPU returns therefore "
                "passes a cryptographic integrity check in your process before it is decrypted and used: Freivalds' "
                "algorithm against secret random vectors held in your process, and a range check.</p>"
                "<ul><li>With the default settings a wrong result passes one check with probability at most "
                "2<sup>-20</sup>.</li>"
                "<li>A failed check is final. The request fails with <code>integrity_check_failed</code>, the model "
                "is blocked until you reset it, and nothing is retried, so a service cannot probe by answering "
                "wrongly and watching for a retry.</li>"
                "<li>Mask material that we help to produce is self-checked in your process, with at least 40 bits of "
                "soundness against errors of our choosing, before any mask is used.</li>"
                "<li>Every downloaded model file is checked against a fingerprint that the library pins itself. A "
                "service that serves another build is refused.</li></ul>"
                "<p>The encryption does not change the result. Tokens and log-probabilities equal those of the same "
                "quantized model run in plain text. We can refuse or delay service. The check is there so that we "
                "cannot make you accept a wrong answer.</p>"),
        Section("not-defended", "What is not defended",
                "<ul><li><strong>A compromised machine on your side.</strong> Whoever controls the machine that runs "
                "your process can read everything your process can.</li>"
                "<li><strong>Traffic analysis of length and timing.</strong> We, and anyone who can watch the "
                "network, see when requests happen, how large they are and how long they take. Token counts are "
                "visible to us.</li>"
                "<li><strong>Availability.</strong> We can refuse or delay service.</li>"
                "<li><strong>Outputs you send elsewhere.</strong> Once your application passes a prompt or an answer "
                "to another system, PGW's properties end there.</li>"
                "<li><strong>The software itself.</strong> Whoever can change the client software on your machine "
                "could read what it handles. Section 9 says how far you can verify a release today.</li></ul>"),
        Section("keys", "Keys and tokens",
                "<h3>The API key</h3>"
                "<p><code>pgw setup</code> asks for the key once, with hidden input, checks it with our service and "
                "stores it in one file, <code>~/.local/state/pgw/api-key</code>, readable by your user only. The "
                "library refuses to read the file when it is a symlink, belongs to another user or is readable by "
                "others. It is plain text on that disk, as an SSH private key without a passphrase is. "
                "<code>pgw logout</code> removes it.</p>"
                "<p>For production, give the process the environment variable <code>PGW_API_KEY</code> from your "
                "secret manager instead. A key that arrives this way is never written to disk by the library. The "
                "key is never printed, logged or put into an error message or a URL.</p>"
                "<p>This platform shows a key once, when you create it. Revoking a key here stops its clients "
                "within a minute.</p>"
                "<h3>Client credentials</h3>"
                "<p>The client's private key is generated on your machine and never leaves it. Our service issues a "
                "client certificate for it (30 days by default), which the library renews while it runs.</p>"
                "<h3>The identity of our service</h3>"
                "<p>Your key pins the certificate authority of our service. A TLS connection to any other server "
                "fails, even if that server has a publicly valid certificate.</p>"
                "<h3>The managed endpoint's access token</h3>"
                "<p>The token is kept in your AWS Secrets Manager. Our servers never receive it. It is not in any "
                "link, output, tag or log. Who may read it from there is decided by your own AWS permissions on that "
                "one secret. There are three ways to get one, from the most convenient to the strictest:</p>"
                "<ul><li><strong>Made in your browser by this platform's quickstart.</strong> The page's code makes "
                "43 random characters (256 bits) with your browser's random generator, shows them once for the "
                "<code>AccessToken</code> field of the AWS form, and keeps them in that browser's storage for this "
                "site. The Chat page then opens your chat signed in: it adds the token to the chat's address as the "
                "fragment (the part after <code>#</code>, which browsers do not send to any server), and your "
                "server's page signs in with it and removes it from the address and the history at once. The token "
                "is never part of a request to our servers: no form, no query string, no cookie, no log, and the "
                "launch link does not carry it. What you rely on here: the code of this page, which we serve. It is "
                "one short file without any network call (<code>endpoint-token.js</code>), and it is not "
                "independently reviewed. The token also passes through your clipboard. Anyone who can use that "
                "browser profile can open the chat.</li>"
                "<li><strong>Made by the stack.</strong> Leave the field empty: AWS makes the token. No browser "
                "holds it; the chat asks for it once per browser.</li>"
                "<li><strong>Your own secret</strong> (<code>AccessTokenSecretArn</code>). The strictest: the token "
                "is issued by your own process and never passes through a page of ours.</li></ul>"
                "<p>The access token is a credential that admits a caller to your endpoint. It is not an encryption "
                "key: the one-time masks are made and kept on your server in every case.</p>"),
        Section("endpoint", "The managed endpoint and its access options",
                "<p>The managed endpoint is one server in your own AWS account that speaks the OpenAI API. It is the "
                "one machine that sees your prompts and answers in plain text, which is why it runs in your account "
                "and not in ours. The stack creates no role, user or key for us, and nobody can log in over SSH.</p>"
                + _table(("Access", "Who can reach it", "Transport encryption (TLS)"), (
                    ("<strong>Private</strong> (the default)",
                     "Only your network: the same VPC, or one with a route to it",
                     "TLS when you give a certificate. Without one, requests inside your network are plain HTTP"),
                    ("<strong>Public</strong> (<code>Access=public</code>)",
                     "The internet, over HTTPS, at an address AWS assigns, through Amazon CloudFront in your account. The server itself keeps no public address",
                     "HTTPS (TLS 1.2 or newer) from your application to CloudFront. From CloudFront to your server, plain HTTP inside your VPC: that last hop is not encrypted"),
                    ("<strong>Your own name and certificate</strong> (<code>InternetFacing=yes</code>)",
                     "The public addresses you list in <code>AllowedCidr</code>",
                     "TLS 1.2 or newer on port 443, with your certificate"),
                ))
                + "<p>Every request must carry the access token, unless you turn the token off for a private endpoint. "
                "The access option changes who can reach your server, not what we can see: the data your server "
                "sends on to our GPUs is encrypted with one-time masks in every case. The access token is a "
                "credential that admits a caller. It is not a key of the encryption.</p>"
                "<p>The service limits wrong tokens and the rate of requests itself, keeps the previous token valid "
                "for a short overlap after a rotation, and writes one line of metadata for each request, never its "
                "contents. An alarm for repeated wrong tokens is documented but not created by the stack. The "
                "documentation advises banks and similar organisations to prefer private access.</p>"
                + _figure(diagrams.public_path())
                + _note(_ENDPOINT_STATUS)),
        Section("software", "Software and releases",
                "<p>The client is proprietary software. Its source is not published. The package you install "
                "contains the client only: the code of our compute service and of this platform is not in it.</p>"
                "<p>Stated plainly, on 2026-12-02: no release has been signed with a real release key or workflow "
                "identity. The signing and verification tooling exists and was exercised with a test key. The package "
                "is not on the public package index. Builds are not reproducible.</p>"
                "<p>What you can do today: the managed endpoint installs one named release and, when the launch link "
                "carries its hash, only the file with exactly that SHA-256; updates wait for your approval by default. "
                "The hash you approve pins the exact file, and nothing more. You cannot yet verify independently "
                "what a release was built from.</p>"),
        Section("review", "Review status and limits",
                "<ul><li><strong>No external security audit of PGW has been completed.</strong> The design, the "
                "arguments and the code have had internal reviews, including adversarial reviews of the mask "
                "schemes.</li>"
                "<li><strong><code>pks-v3</code> is pending external review</strong>: an independent run of the "
                "lattice estimator on its parameters and a cryptographer's sign-off. The library uses it only with "
                "an explicit acknowledgement of this status.</li>"
                "<li><code>mlwe</code> has not been externally audited either. If your policy requires no lattice "
                "assumption, use <code>plain</code>, the default on the standard schedule.</li>"
                "<li>The one-time pad argument and the Freivalds bound are standard results. Their application "
                "here has not been checked by an independent party.</li>"
                "<li>Integrations with hardware security modules and cloud key services have not run against real "
                "services.</li></ul>"
                "<p>Treat <code>integrity_check_failed</code> and <code>mask_reuse</code> errors as security events: "
                "do not retry automatically, and report them to us with the time and the request id.</p>"),
    ),
    glossary=(
        ("Encryption", "In PGW: hiding a value by adding a secret one-time mask to it before it leaves your process, so that our GPUs compute on data they cannot read. Not the same as TLS, the standard transport encryption of a connection."),
        ("One-time mask", "A fresh, uniformly random value added to a value before it leaves your process, and removed from the result. Used once. It is the key of the encryption."),
        ("Key", "In this paper: a one-time mask, or the secret seed it is derived from. Keys are made and kept in your process. The API key and the access token are credentials, not encryption keys."),
        ("Cryptographic integrity check", "The check your process runs on every result before it decrypts and uses it: Freivalds' algorithm with secret random vectors, and a range check. Section 5 states its bound."),
        ("One-time pad", "The argument that a value hidden by a uniformly random mask that is used once reveals nothing about the value."),
        ("Freivalds' algorithm", "A fast randomised check that a matrix product is correct, without recomputing it."),
        ("Metadata", "Facts about a request other than its content: the model, token counts, sizes and timing."),
        ("Mask scheme", "How masks are produced: on your machine (plain) or with our help on encrypted data (pks-v3, mlwe)."),
        ("Managed endpoint", "A server in your own AWS account, created from our launch template, that runs the client library and speaks the OpenAI API."),
        ("Access token", "A random secret that every request to a managed endpoint must carry. It is kept in your AWS Secrets Manager. It is a credential, not an encryption key."),
    ),
    not_claimed=(
        "That the protocol or its implementation has been independently reviewed or audited. It has not.",
        "Any certification or compliance attestation. None is held or implied.",
        "Protection of a machine on your side that is compromised.",
        "That request lengths, token counts or timing are hidden. They are visible to us.",
        "Information-theoretic secrecy as deployed. Masks are derived from seeds by a standard generator, and the provider-assisted mask schemes rest on lattice assumptions.",
        "That releases are signed or reproducibly built. They are not yet.",
        "Availability. We can refuse or delay service.",
    ),
    sources=("docs/sdk/security.md", CONCEPTS, "docs/sdk/reliability.md", ENDPOINT, "SPEC.md (section 3)",
             "RELEASING.md", STATUS),
)

# =====================================================================================================
# (ii) Performance
# =====================================================================================================
PERFORMANCE = Paper(
    slug="performance",
    title="Performance",
    subtitle="Measured token rates, their conditions, and what decides speed",
    teaser="Measured token rates with their conditions, and what to size.",
    date="2026-12-02",
    version="1.0",
    summary=("This paper reports the token rates of encrypted inference that we measured on 2026-12-01 for three model sizes, with the exact "
             "conditions, and explains what decides speed: the number of network round trips each token needs, and "
             "therefore the distance between your server and our GPUs. It also says what varies, what a customer "
             "should size, and which target was not reached."),
    notice=("<strong>Read the conditions with the numbers.</strong> Every rate below is one stream, in one AWS "
            "region, on one day, with the client in the same zone as the GPU. Your rate depends on your server and "
            "on the network path between it and our service."),
    sections=(
        Section("results", "Measured rates",
                "<p>All figures: the shipped protocol in its cryptographic mode (encrypted inference with one-time masks), standard schedule, speculation off, a chat prompt, "
                + fig("64", STATUS) + "-token answers, one stream, answers bit-identical to the plain-text reference. "
                "Measured live on " + fig("2026-12-01", STATUS) + " in AWS us-east-2.</p>"
                + _table(("Model", "Tokens per second", "Per token: GPU + network + client, ms", "Note"), (
                    ("Qwen2.5 7B", fig("25.7 to 26.1", STATUS), fig("8.3 + 19 + 11 to 12", STATUS),
                     "Was " + fig("20.0", STATUS) + " the night before and " + fig("23.5", STATUS) + " at midday"),
                    ("Qwen2.5 14B", fig("14.6", STATUS), fig("15.5 + 33.2 + 19.9", STATUS),
                     fig("15.4", STATUS) + " on an earlier pair of machines with a better network path"),
                    ("Qwen2.5 32B", fig("7.67", STATUS), fig("40.9 + 52.9 + 36.7", STATUS),
                     "Was " + fig("5.17", STATUS) + " the night before. The target of " + fig("10", STATUS) + " was not reached"),
                ), "Source: STATUS.md, section of 2026-12-01 (afternoon and evening).")
                + "<p>The 14B and 32B models ran through a measurement-only preview. They are not in the list of "
                "supported models.</p>"),
        Section("conditions", "Conditions of the measurement",
                _table(("Item", "Value"), (
                    ("GPU", "One NVIDIA L40S (AWS <code>" + fig("g6e.xlarge", STATUS) + "</code>)"),
                    ("Client", "A " + fig("32", STATUS) + "-vCPU server (<code>" + fig("c7i.8xlarge", STATUS)
                     + "</code>) in the same zone, no placement group"),
                    ("Region and date", "AWS us-east-2, " + fig("2026-12-01", STATUS)),
                    ("Method", fig("64", B7) + " tokens, " + fig("3", B7) + " measured runs after one discarded, the median; one stream"),
                    ("Settings", "Standard schedule, speculation off, masks made on the client (the default)"),
                    ("Answers", "Bit-identical to the reference in every run"),
                ))
                + "<p>A customer's own account gives the same kind of machines: ordinary same-zone instances, without "
                "a placement group.</p>"),
        Section("why", "What decides speed",
                "<p>Generating one token needs a chain of round trips between your server and our GPU, one after the "
                "other: four per transformer layer, plus one. That is " + fig("113", CONCEPTS) + " round trips per token "
                "for the 7B model and " + fig("257", B32) + " for the 32B model. Each round trip costs at least the "
                "network round-trip time, so that time multiplies.</p>"
                "<p>The time per token therefore has three parts, as in the table above: the GPU's work, the network "
                "and its handling on both ends, and your server's own work between round trips (encryption, integrity checks, "
                "attention, sampling). At 7B the GPU is the smallest of the three.</p>"
                "<h3>The same-data-centre rule</h3>"
                "<p>Run the process that uses the client library in the same data centre as our GPUs. Your users can be "
                "anywhere: the call from a user to your application crosses the long distance once per request, not "
                "once per round trip. The documentation's estimates, not measurements, for the 7B model:</p>"
                + _table(("Where your server runs", "Round-trip time (estimate)", "Added per token (estimate)"), (
                    ("Same data centre as our GPU", fig("0.1-0.3 ms", CONCEPTS), fig("+0.01 to +0.035 s", CONCEPTS)),
                    ("Same cloud region, other zone", fig("0.5-1 ms", CONCEPTS), fig("+0.05 to +0.11 s", CONCEPTS)),
                    ("Other region on the same continent", fig("10-30 ms", CONCEPTS), fig("+1.1 to +3.4 s", CONCEPTS)),
                ), "Source: docs/sdk/concepts.md. Estimates.")
                + "<p>One measurement shows the effect of a slower link. On " + fig("2026-12-01", STATUS) + " the same 7B "
                "model ran at " + fig("7.7-8.9", STATUS) + " tokens per second between two machines of another provider "
                "whose link to each other was the bound.</p>"),
        Section("varies", "What varies",
                "<ul><li><strong>The network path.</strong> The 14B rate varies between " + fig("14", STATUS) + " and "
                + fig("15.5", STATUS) + " tokens per second with the path AWS assigns between the two machines. At 7B, "
                "a second client of the same type, whose path was " + fig("0.03", B7) + " ms longer per round trip, "
                "ran at " + fig("18.1-19.0", B7) + " where the first ran at " + fig("20.0", STATUS) + ".</li>"
                "<li><strong>The client's processor.</strong> The client's share of each token is its own CPU work. A "
                "newer processor type lowered it in our runs.</li>"
                "<li><strong>Memory on the client.</strong> When the model files and the stock of masks no longer fit "
                "in the server's memory, the client's time per token rises from " + fig("18-20", B7) + " to "
                + fig("33-37", B7) + " ms at 7B. The library now sizes the stock to the machine.</li>"
                "<li><strong>Making masks during an answer.</strong> At 14B the rate was " + fig("8.96", B32)
                + " tokens per second while masks were being made beside the answer and " + fig("15.36", B32)
                + " with the mask stock already filled.</li>"
                "<li><strong>The kind of text.</strong> The rates above are for open chat. Speculation is off by "
                "default: on open chat every speculation setting was slower than off in our 7B runs.</li>"
                "<li><strong>Load.</strong> All figures are one stream. Concurrent requests share round trips, and "
                "we have not included multi-stream figures here.</li></ul>"),
        Section("size", "What to size",
                "<ul><li><strong>Place first.</strong> A server in the same data centre zone as our GPUs matters more "
                "than any other choice.</li>"
                "<li><strong>Processor.</strong> The measurements used " + fig("32", STATUS) + " vCPUs. The managed "
                "endpoint creates a server with " + fig("32", ENDPOINT) + " CPUs. No GPU is needed on your side.</li>"
                "<li><strong>Memory and disk.</strong> The model files and the mask stock must fit in memory together. "
                "The measured clients had " + fig("64", B7) + " GB of memory.</li>"
                "<li><strong>Network.</strong> The protocol moves several megabytes per token between your server and "
                "our service. Within one zone this is not a limit. At volume its transfer cost can be a real item on "
                "your cloud bill.</li>"
                "<li><strong>Measure.</strong> <code>pgw setup</code> measures the connection and prints the speed "
                "to expect. <code>pgw sdk netcheck</code> measures the round-trip time on its own.</li></ul>"),
        Section("not-reached", "What was not reached, and what is open",
                "<ul><li><strong>32B at " + fig("10", STATUS) + " tokens per second.</strong> The measured time is "
                + fig("130", STATUS) + " ms per token against a target of " + fig("100", STATUS) + ". The GPU's share ("
                + fig("41", STATUS) + " ms) is the memory rate of this GPU type.</li>"
                "<li><strong>7B at " + fig("25", B7) + " on the first night.</strong> It was reached the next "
                "evening, as in the table.</li>"
                "<li><strong>Other regions, other GPU types and several streams per GPU</strong> are not reported "
                "here.</li>"
                "<li><strong>GPU capacity.</strong> On the day of the measurement, GPU capacity in the region was "
                "unavailable for long stretches.</li></ul>"),
    ),
    glossary=(
        ("Token", "A piece of text, roughly a short word or part of a word. Models read and write tokens."),
        ("Round trip", "One exchange between your server and our GPU: encrypted data out, an encrypted result back."),
        ("Round-trip time", "The time the network needs for one such exchange."),
        ("Same zone", "Two machines in the same availability zone of a cloud region: in practice, the same data centre."),
        ("Speculation", "An optional technique that drafts several tokens ahead. Off by default."),
        ("Mask stock", "One-time masks, the keys of the encryption, that your server prepares ahead of use."),
        ("vCPU", "One hardware thread of a cloud server's processor."),
    ),
    not_claimed=(
        "That you will measure the same rates. They hold for the stated machines, zone and day.",
        "Any rate for several concurrent streams, for other regions or for other GPU types.",
        "That the 14B and 32B models are supported products. They ran as a measurement-only preview.",
        "A service level. These are measurements, not commitments.",
    ),
    sources=(STATUS + " (2026-12-01 sections)", B32, B7, CONCEPTS, ENDPOINT),
)

# =====================================================================================================
# (iii) Deployment and operations
# =====================================================================================================
DEPLOYMENT = Paper(
    slug="deployment",
    title="Deployment and operations",
    subtitle="The two ways to start, the managed endpoint in your account, and how to run it",
    teaser="The two ways to start, the endpoint in your account, cost, updates.",
    date="2026-12-03",
    version="1.1",
    summary=("PGW is encrypted inference, and it needs one machine on your side: a server that runs the client library, encrypts what it sends to our GPUs and keeps the keys, close to our GPUs. You "
             "can use a server you already have, or let a launch template create one in your own AWS account. This "
             "paper describes both ways, what the template creates, who can reach the endpoint, what we can and "
             "cannot access, what you pay AWS for, and how the endpoint is updated and removed."),
    notice=_ENDPOINT_STATUS,
    sections=(
        Section("ways", "Two ways to start",
                _figure(diagrams.two_ways())
                + "<p><strong>You have a server.</strong> Run one line on it. It installs the client package and runs "
                "<code>pgw setup</code>, which asks for your API key, checks the machine, measures the connection to "
                "our service, downloads and verifies the model and starts making one-time masks, the keys of the encryption. Then call the model from "
                "your code with the OpenAI interface.</p>"
                "<p><strong>You need a server.</strong> In the quickstart, choose <em>I need a server</em>. Where we "
                "have turned it on for your region:</p>"
                "<ol><li>Create an API key. It is shown once.</li>"
                "<li>Press <em>Launch in AWS</em>. AWS CloudFormation opens in your account with everything filled "
                "in except one field. Paste the key into it, tick the box that lets the stack create its own "
                "roles, and press <em>Create stack</em>.</li>"
                "<li>When the stack's status is CREATE_COMPLETE, open its Outputs tab and run the line called "
                "<code>Connect</code>. Your existing OpenAI code then uses the endpoint.</li></ol>"
                + _figure(diagrams.launch_flow())
                + "<p>Otherwise, start one Linux server in the same cloud region as our service and run the one "
                "line on it.</p>"),
        Section("placement", "Placement",
                "<p>Every generated token needs about a hundred small exchanges between your server and our GPUs. "
                "The server must therefore be in the same data centre as our GPUs. Your users can be anywhere: only "
                "the process that runs the client library must be close.</p>"
                "<p>The launch template places the server in the right zone by itself: the launch link carries the "
                "zone. For a server of your own, the quickstart names the region, and <code>pgw setup</code> "
                "measures the connection and prints the speed to expect.</p>"),
        Section("own", "A server you already have",
                _table(("Requirement", "Value"), (
                    ("Operating system", "Linux x86_64 with glibc 2.34 or newer. Other platforms are planned and not yet released"),
                    ("Python", "3.11, 3.12 or 3.13"),
                    ("Network", "Outbound HTTPS to our service"),
                    ("GPU", "None"),
                ), "Source: docs/sdk/quickstart.md.")
                + "<p>To keep your existing code, run <code>pgw sdk serve</code>: it serves the model on that machine "
                "with the OpenAI API. Prompts and answers are plain text on that port. Keep it inside your own "
                "network, and require a bearer token with <code>--token-file</code>.</p>"),
        Section("creates", "The managed endpoint: what the click creates",
                "<p>All of it is in your account and visible in the stack's Resources tab.</p>"
                + _table(("What", "Why"), (
                    ("Your API key as a secret in AWS Secrets Manager", "The server reads it from there. It is never in a start-up script, a tag, a log or an output"),
                    ("An access token, also a secret", "Every request to the endpoint must carry it"),
                    ("One server (32 CPUs; four fallback types if AWS has none free)", "It runs the OpenAI-compatible service of the client library"),
                    ("A group that keeps that one server running", "A server that stops answering is replaced automatically"),
                    ("An internal load balancer", "One address that stays the same when the server is replaced"),
                    ("Only with public access: a CloudFront distribution and its private connection to the load balancer", "The HTTPS address that works from anywhere"),
                    ("Firewall rules", "Only your private network can call the endpoint, unless you choose public access or name the addresses and give a certificate. No SSH"),
                    ("A role for the server", "It may read those two secrets and write its own logs and metrics. Nothing else"),
                    ("A log group in your CloudWatch Logs", "The server's start-up log and service log"),
                    ("A small network (VPC), only if you named none", "So that a trial needs no preparation"),
                ), "Source: docs/sdk/managed-endpoint.md.")),
        Section("access", "Who can reach the endpoint",
                "<p>One choice in the form, <code>Access</code>, decides this.</p>"
                "<h3>Private (the default)</h3>"
                "<p>The endpoint has an address inside your network and nothing on the internet can connect to it. "
                "Your applications reach it from the same VPC, or from a network with a route to it: VPC peering, a "
                "transit gateway, your VPN or Direct Connect. <code>AllowedCidr</code> narrows who may call to up to "
                "eight address ranges. With a certificate the private endpoint speaks TLS. Without one, requests "
                "inside your network are plain HTTP.</p>"
                "<h3>Public</h3>"
                "<p>With <code>Access=public</code> the stack adds Amazon CloudFront, in your account, in front of the "
                "endpoint. The endpoint then has an HTTPS address under <code>cloudfront.net</code> with a name AWS "
                "assigns. You need no domain and no certificate.</p>"
                "<ul><li>The server keeps no public address. The load balancer stays internal and admits CloudFront "
                "and the client group only.</li>"
                "<li>Your request is encrypted in transit (HTTPS only, TLS 1.2 or newer) from your application to CloudFront. "
                "From there it travels to your server inside your VPC as plain HTTP. That last hop is not "
                "encrypted. The data your server sends on to our GPUs is encrypted by the product either way.</li>"
                "<li>A request ends if the server sends nothing for 120 seconds, so ask for streaming for long "
                "answers. A request may be up to 8 MiB.</li>"
                "<li><code>AllowedCidr</code> limits the public addresses that may call.</li></ul>"
                                + _figure(diagrams.public_path())
                + "<p>For public access the service limits wrong tokens and the rate of requests, keeps the previous "
                "token valid for a short overlap after a rotation, and logs metadata only. The stack does not create "
                "an alarm for repeated wrong tokens; the documentation gives the pattern for one.</p>"
                "<h3>Your own name and certificate</h3>"
                "<p>Set <code>InternetFacing=yes</code> with a certificate from AWS Certificate Manager, the name on "
                "it and the public addresses that may call. The endpoint then speaks TLS 1.2 or newer on port 443 and "
                "admits those addresses only. The form refuses a public address without a certificate or without "
                "that list.</p>"
                + _note("The documentation's advice for banks and similar organisations: prefer private. If you need "
                        "access from outside, use your own name and certificate when your rules require that you hold "
                        "the certificate, that TLS reaches your own load balancer, or that no content-delivery service "
                        "sits in the path.")
                + "<h3>The access token</h3>"
                "<p>Every request must carry the access token, so that reaching the endpoint is not enough to use it. "
                "One line from the stack's Outputs (<code>Connect</code>) reads the token with your own AWS sign-in "
                "and sets it, with the endpoint's address, for your shell. Your existing OpenAI code then runs "
                "unchanged.</p>"),
        Section("see", "What we can and cannot access",
                _table(("", ""), (
                    ("Your prompts and answers", "We cannot see them. They are in plain text only on the server in your account, which encrypts what it sends to our GPUs and keeps the keys"),
                    ("Your API key", "It is in your Secrets Manager. We know the key, because we issued it"),
                    ("The server", "We have no access. The stack creates no role, user or key for us. Nobody can log in over SSH"),
                    ("Logs and metrics", "They go to your CloudWatch, not to us. The service does not log the content of requests"),
                    ("What we do see", "The encrypted traffic your server sends to our service, when and how much, from which address, and which model your key uses"),
                ), "Source: docs/sdk/managed-endpoint.md.")
                + "<p><strong>The software is the remaining trust.</strong> Whoever can change the software on the server "
                "could, in principle, read what it handles. The server installs one named release and, when the link "
                "carries its hash, only the file with exactly that SHA-256. The client's source is not published, "
                "releases are not signed and builds are not reproducible, so today the hash you approve pins the "
                "exact file, and nothing more.</p>"),
        Section("cost", "What it costs to run",
                "<p>You pay AWS, not us, for what the stack runs: the server, its disk (270 GiB at 7B), the load balancer, "
                "the two secrets, the logs and the network traffic. The server is the main item and runs all the "
                "time. Public access adds nothing while idle.</p>"
                + _table(("Server type", "Per hour"), (
                    ("c8i.8xlarge (first choice)", "$1.50"),
                    ("c7i.8xlarge", "$1.43"),
                    ("m8i.8xlarge", "$1.69"),
                    ("m7i.8xlarge", "$1.61"),
                    ("r7i.8xlarge (last choice)", "$2.12"),
                ), "On-demand Linux prices in us-east-2 on 2026-12-01, as recorded by our test tooling. Check the current AWS price list for your region.")
                + "<p>Network traffic between the server and our service can be a real item at volume, because the "
                "protocol moves several megabytes per token. During an update two servers run for a while.</p>"),
        Section("operate", "Health, updates and removal",
                "<h3>Health</h3>"
                "<p>The load balancer asks the server every 30 seconds whether it is alive. A crashed service is "
                "restarted on the server within seconds. A server that stays silent for a few minutes is replaced by "
                "a new one at the same address. With one server, the endpoint is unavailable while its replacement "
                "starts.</p>"
                "<h3>Updates</h3>"
                "<p>By default you approve each update. We tell you when a release is out, with its version and hash. "
                "You change the version in the stack. CloudFormation starts a new server, waits until it answers, "
                "then retires the old one. The first answers from the new server are slower while it builds its "
                "stock of one-time masks.</p>"
                "<p>With the automatic policy the server is also replaced once a week by a fresh one with the newest "
                "operating system image and the same pinned release. It does not move you to a new PGW release on "
                "its own.</p>"
                "<h3>Removal</h3>"
                "<p>Delete the stack in CloudFormation. That removes the server, its disk, the load balancer, the "
                "roles, the log group, the secrets, the network the stack created and, with public access, the "
                "CloudFront distribution. A bucket of access logs, if you turned them on, stays until you delete it. "
                "Nothing of yours outside the stack is touched. Revoke the API key on this platform if you no longer "
                "need it.</p>"),
    ),
    glossary=(
        ("Managed endpoint", "A server in your own AWS account, created from our launch template, that speaks the OpenAI API."),
        ("Launch template", "An AWS CloudFormation template. Launching it creates a stack: a set of resources in your account."),
        ("Stack", "The resources one launch created. Deleting the stack removes them."),
        ("VPC", "A private network in your AWS account."),
        ("CloudFront", "An AWS service that gives a resource in your account an HTTPS address reachable from the internet."),
        ("Access token", "A random secret that every request to the endpoint must carry. A credential, not an encryption key."),
        ("Encrypted inference", "Our GPUs compute on data that your server encrypted with one-time masks. The keys stay on your server."),
        ("API key", "The key that lets the client library use our service. You create it on this platform."),
    ),
    not_claimed=(
        "That a launch in an AWS account other than the one our service runs in works. It has not been tested yet.",
        "Current prices. The prices are those recorded on the stated date for one region.",
        "That we can operate, repair or inspect the server for you. We have no access to it.",
        "That releases are signed or reproducibly built. They are not yet.",
        "Availability figures. With one server, the endpoint is unavailable while a replacement starts.",
    ),
    sources=(ENDPOINT, "docs/sdk/quickstart.md", "docs/sdk/onboarding.md", CONCEPTS),
)

PAPERS: tuple[Paper, ...] = (SECURITY, PERFORMANCE, DEPLOYMENT)


def by_slug(slug: str) -> Paper | None:
    return next((p for p in PAPERS if p.slug == slug), None)


# =====================================================================================================
# Rendering
# =====================================================================================================
def links(prefix: str) -> str:
    """The three papers as one sentence of links (the quickstart's Details)."""
    items = ", ".join(f'<a href="{e(prefix)}/resources/{p.slug}">{e(p.title)}</a>' for p in PAPERS)
    return f"<p>Papers: {items}.</p>"


def render(paper: Paper, *, prefix: str, signed_in: bool) -> str:
    """The reading layout: a bar, a table of contents and the sheet. Prints as a document."""
    numbered = [*paper.sections,
                Section("glossary", "Glossary", '<dl class="paper-glossary">' + "".join(
                    f"<div><dt>{e(t)}</dt><dd>{e(d)}</dd></div>" for t, d in paper.glossary) + "</dl>"),
                Section("not-claimed", "What this paper does not claim",
                        '<div class="paper-box"><div class="paper-box-title">This paper does not claim</div><ul>'
                        + "".join(f"<li>{e(c)}</li>" for c in paper.not_claimed) + "</ul></div>"
                        '<p class="paper-sources">Written from: ' + "; ".join(f"<code>{e(s)}</code>" for s in paper.sources)
                        + ".</p>")]
    toc = "".join(f'<li><a href="#{e(s.id)}"><span class="toc-n">{i}</span><span>{e(s.title)}</span></a></li>'
                  for i, s in enumerate(numbered, 1))
    body = "".join(
        f'<section class="paper-section" id="{e(s.id)}" aria-labelledby="{e(s.id)}-h">'
        f'<h2 class="paper-h2" id="{e(s.id)}-h"><span class="sec-n">{i}</span><span>{e(s.title)}</span></h2>{s.html}</section>'
        for i, s in enumerate(numbered, 1))
    back, back_label = ((f"{prefix}/resources", "Resources") if signed_in else (f"{prefix}/login", "Sign in"))
    bar = (
        '<header class="paper-bar"><div class="paper-bar-left">'
        f'<a class="brand" href="{e(prefix)}/">{WORDMARK}</a>'
        f'<a class="paper-back" href="{e(back)}">{icon("arrow-left", 14)}{back_label}</a></div>'
        '<div class="paper-bar-right">'
        f'<button type="button" class="btn btn-secondary btn-sm" data-print hidden>{icon("print", 14)}'
        '<span class="print-label">Print or save as PDF</span></button>'
        '<button type="button" class="btn btn-ghost btn-sm btn-icon theme-toggle" aria-label="Toggle dark theme" '
        f'title="Toggle theme" hidden><span class="theme-icon-dark">{icon("moon")}</span>'
        f'<span class="theme-icon-light">{icon("sun")}</span></button></div></header>'
    )
    head = (
        '<header class="paper-head">'
        '<p class="paper-kicker">PGW paper</p>'
        f'<h1 class="paper-title">{e(paper.title)}</h1><p class="paper-sub">{e(paper.subtitle)}</p>'
        f'<dl class="paper-meta"><div><dt>Date</dt><dd>{e(paper.date)}</dd></div>'
        f'<div><dt>Version</dt><dd>{e(paper.version)}</dd></div>'
        '<div><dt>Publisher</dt><dd>PGW</dd></div></dl>'
        f'<p class="paper-summary">{e(paper.summary)}</p>'
        f'<div class="paper-notice" role="note">{paper.notice}</div></header>'
    )
    nav = (f'<nav class="paper-toc" aria-label="Contents"><div class="paper-toc-title">Contents</div><ol>{toc}</ol></nav>')
    end = (f'<p class="paper-end">PGW · {e(paper.title)} · version {e(paper.version)} · {e(paper.date)}</p>')
    return (f'<a class="skip-link" href="#main">Skip to content</a>{bar}'
            f'<main id="main" class="paper-layout paper-{e(paper.slug)}" tabindex="-1"><article class="paper-article">'
            f'{head}{nav}<div class="paper-body">{body}{end}</div></article></main>')


def index_page(prefix: str) -> str:
    """Resources, inside the shell: the three papers, then the five drawings."""
    from pgw.platform.ui import REVIEW_STATUS, page_head

    cards = "".join(
        f'<a class="res-card" href="{e(prefix)}/resources/{p.slug}"><span class="res-kicker">Paper</span>'
        f'<span class="res-title">{e(p.title)}</span><span class="res-text">{e(p.subtitle)}.</span>'
        f'<span class="res-meta"><span>Version {e(p.version)} · {e(p.date)}</span>'
        f'<span class="card-link">Read {icon("arrow-right", 12)}</span></span></a>' for p in PAPERS)
    return (
        page_head("Resources", "Three papers: for the people who review, size and run PGW. Each prints as a document.")
        + f'<div class="res-list">{cards}</div>'
        '<h2 class="section-title">At a glance</h2>'
        '<p class="section-desc">Five drawings: the data path, what we see, how to start, the launch in AWS, and a '
        'public endpoint.</p>'
        f'<div class="dgm-grid"><div class="dgm-panel span-2">{diagrams.request_flow()}</div>'
        f'<div class="dgm-panel">{diagrams.visibility()}</div><div class="dgm-panel">{diagrams.two_ways()}</div>'
        f'<div class="dgm-panel">{diagrams.launch_flow()}</div><div class="dgm-panel">{diagrams.public_path()}</div>'
        f'</div><p class="review-status">{icon("info", 14)}<span>{e(REVIEW_STATUS)} <a href="{e(prefix)}/resources/security#review">Review status and limits'
        '</a></span></p>'
    )
