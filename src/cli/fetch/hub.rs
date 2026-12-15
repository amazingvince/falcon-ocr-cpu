//! The network source: HTTPS GET requests to the Hugging Face Hub through
//! ureq with rustls and the Mozilla root certificates bundled in the binary
//! (`webpki-roots`; the system's own roots are not read).
//!
//! The Hub answers a `resolve` URL of a large file with a redirect to its
//! storage host. ureq follows up to 10 redirects and keeps every request
//! header but `Authorization`, `Cookie` and `Content-Length`, so the `Range`
//! header of a resumed request reaches the storage host. The agent takes a
//! proxy from the first valid one of `ALL_PROXY`, `HTTPS_PROXY` and
//! `HTTP_PROXY` (each also in lower case) for every request, and honours
//! `NO_PROXY`. Only HTTP and HTTPS proxies are supported.
use std::time::Duration;

use anyhow::anyhow;
use ureq::{
    Agent, ResponseExt,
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

/// HTTPS requests through one agent, which reuses its connections.
pub(super) struct Hub {
    /// The configured agent.
    agent: Agent,
}

impl Hub {
    /// An agent that reports statuses instead of failing on them and
    /// identifies itself only as `focr/<version>`.
    pub(super) fn new() -> anyhow::Result<Self> {
        let agent = Agent::config_builder()
            .http_status_as_error(false)
            .user_agent(concat!("focr/", env!("CARGO_PKG_VERSION")))
            .timeout_connect(Some(CONNECT_TIMEOUT))
            .timeout_per_read(Some(READ_TIMEOUT))
            .build()
            .new_agent();
        Ok(Self { agent })
    }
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
    let (first, _) = range.split_once('-')?;
    Some((first.trim().parse().ok()?, total.trim().parse().ok()))
}
