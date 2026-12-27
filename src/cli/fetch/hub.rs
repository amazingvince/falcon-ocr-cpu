//! The network source: HTTPS GET requests to the Hugging Face Hub through
//! ureq with rustls and the Mozilla root certificates bundled in the binary
//! (`webpki-roots`; the system's own roots are not read). The download talks
//! to one public host and its CDN, and every file is checked against a
//! pinned SHA-256, so the bundled roots are enough; a platform verifier
//! would add a dependency per platform and make one command behave
//! differently from host to host. A network that needs its own root, or the
//! Windows system proxy, fetches the files with `hf download`, which the
//! error names.
//!
//! The Hub answers a `resolve` URL of a large file with a redirect to its
//! storage host. ureq follows up to 10 redirects, HTTPS ones only (a
//! redirect to `http://` fails the request), and keeps every request header
//! but `Authorization`, `Cookie` and `Content-Length`, so the `Range`
//! header of a resumed request reaches the storage host. The agent takes a
//! proxy from the first valid one of `ALL_PROXY`, `HTTPS_PROXY` and
//! `HTTP_PROXY` (each also in lower case) for every request, and honours
//! `NO_PROXY`. Only HTTP and HTTPS proxies are supported: a SOCKS one fails
//! before any connection is made, whatever `NO_PROXY` says, since a
//! redirect goes to a host that the list need not exempt and ureq, built
//! without SOCKS, would connect to it directly.
use std::time::Duration;

use anyhow::{anyhow, bail};
use ureq::{
    Agent, Proxy, ProxyProtocol, ResponseExt,
    config::Config,
    http::{HeaderMap, header},
};

use super::{
    Published,
    store::{Body, Failure, Source},
    url,
};

/// Limit on making a connection: resolving a proxy, connecting and the TLS
/// handshake.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(30);
/// Limit on each read from a connection, response headers and body alike.
/// No limit applies to a whole request, since a file can be over 1 GB.
const READ_TIMEOUT: Duration = Duration::from_secs(30);
/// The variables ureq takes its proxy from, in its order
/// (`Proxy::try_from_env`): the first whose value is a valid proxy URL.
const PROXY_VARIABLES: [&str; 6] = [
    "ALL_PROXY",
    "all_proxy",
    "HTTPS_PROXY",
    "https_proxy",
    "HTTP_PROXY",
    "http_proxy",
];

/// HTTPS requests through one agent, which reuses its connections.
pub(crate) struct Hub {
    /// The configured agent.
    agent: Agent,
}

impl Hub {
    /// An agent configured by [`config`], unless the proxy it would use
    /// for the Hub is a SOCKS one ([`refuse_socks`]).
    pub(super) fn new() -> anyhow::Result<Self> {
        let agent = config().new_agent();
        refuse_socks(agent.config().proxy(), |name| std::env::var(name).ok())?;
        Ok(Self { agent })
    }
}

/// The agent's configuration: statuses reported instead of failing,
/// requests and redirects over HTTPS only, the timeouts, and `focr/<version>`
/// as the only identification.
pub(super) fn config() -> Config {
    Agent::config_builder()
        .http_status_as_error(false)
        .https_only(true)
        .user_agent(concat!("focr/", env!("CARGO_PKG_VERSION")))
        .timeout_connect(Some(CONNECT_TIMEOUT))
        .timeout_per_read(Some(READ_TIMEOUT))
        .build()
}

/// Fail when `proxy`, the agent's, is a SOCKS proxy: this build has no SOCKS
/// support, and ureq would only log a warning and connect without it. A
/// `NO_PROXY` list that exempts `huggingface.co` does not make it safe,
/// since each redirect is a request to another host, which the list need not
/// exempt and which would then also connect directly. The error names the
/// variable it came from, the first of [`PROXY_VARIABLES`] whose value (as
/// `variable` reads it) is a valid proxy URL, and not the URL, which can
/// hold a password.
pub(super) fn refuse_socks(proxy: Option<&Proxy>, variable: impl Fn(&str) -> Option<String>) -> anyhow::Result<()> {
    let Some(proxy) = proxy else {
        return Ok(());
    };
    let socks = matches!(
        proxy.protocol(),
        ProxyProtocol::Socks4 | ProxyProtocol::Socks4A | ProxyProtocol::Socks5 | ProxyProtocol::Socks5h
    );
    if !socks {
        return Ok(());
    }
    let name = PROXY_VARIABLES
        .into_iter()
        .find(|name| variable(name).is_some_and(|value| Proxy::new(&value).is_ok()))
        .unwrap_or("the proxy variable");
    bail!(
        "{name} names a {} proxy, which focr cannot use (it speaks only to HTTP and HTTPS proxies): set {name} to \
         an HTTP proxy or unset it for this command",
        proxy.uri().scheme_str().unwrap_or("SOCKS")
    )
}

impl Source for Hub {
    /// GET [`url`] of `file`, with `Range: bytes=<offset>-` past the first
    /// byte. 200 sends the whole file and 206 the range it names; 416 is out
    /// of range; 408, 429, 5xx and network errors are transient; any other
    /// status (401, 403 and 404 among them) fails at once.
    fn open(&mut self, file: &Published, offset: u64) -> Result<Body, Failure> {
        let url = url(file);
        let mut request = self.agent.get(&url);
        if offset > 0 {
            request = request.header(header::RANGE, format!("bytes={offset}-"));
        }
        let response = request.call().map_err(|error| classify(error, &url))?;
        let status = response.status();
        let origin = response.get_uri().host().unwrap_or("the server").to_owned();
        let (start, total) = match status.as_u16() {
            200 => (0, response.body().content_length()),
            206 => content_range(response.headers())
                .ok_or_else(|| anyhow!("{origin} answered {url} with 206 and no valid Content-Range"))?,
            416 => return Err(Failure::OutOfRange),
            408 | 429 | 500..=599 => return Err(Failure::Transient(format!("HTTP {status} from {origin}"))),
            _ => return Err(anyhow!("HTTP {status} from {origin} for {url}").into()),
        };
        Ok(Body {
            start,
            total,
            origin,
            reader: Box::new(response.into_body().into_reader()),
        })
    }
}

/// Sort a request error: trouble on the network is worth another attempt; a
/// TLS, address, proxy setting or redirect-loop error is not.
fn classify(error: ureq::Error, url: &str) -> Failure {
    match error {
        ureq::Error::Io(_)
        | ureq::Error::Timeout(_)
        | ureq::Error::HostNotFound
        | ureq::Error::ConnectionFailed
        | ureq::Error::Protocol(_) => Failure::Transient(format!("requesting {url}: {error}")),
        error => anyhow::Error::new(error).context(format!("requesting {url}")).into(),
    }
}

/// The first byte and the total size in `Content-Range:
/// bytes <first>-<last>/<total>`; the total is `None` when the server
/// writes `*` for it.
pub(super) fn content_range(headers: &HeaderMap) -> Option<(u64, Option<u64>)> {
    let value = headers.get(header::CONTENT_RANGE)?.to_str().ok()?;
    let (range, total) = value.trim().strip_prefix("bytes ")?.split_once('/')?;
    let (first, last) = range.split_once('-')?;
    let first: u64 = first.trim().parse().ok()?;
    let last: u64 = last.trim().parse().ok()?;
    let total = match total.trim() {
        "*" => None,
        total => Some(total.parse::<u64>().ok()?),
    };
    (first <= last && total.is_none_or(|total| last < total)).then_some((first, total))
}
