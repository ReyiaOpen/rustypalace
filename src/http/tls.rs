//! HTTPS for the server, with a certificate that can be renewed while it runs.

use std::io;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, ensure};
use axum::serve;
use rustls::ServerConfig;
use tokio::net::{TcpListener, TcpStream};
use tokio::task::JoinSet;
use tokio::time::{Interval, interval, timeout};
use tokio_rustls::TlsAcceptor;
use tokio_rustls::server::TlsStream;

/// How long a client may take to agree on a connection.
const HANDSHAKE: Duration = Duration::from_secs(10);
/// How often the files are looked at for a renewed certificate.
const RENEWAL: Duration = Duration::from_secs(60);

/// The PEM files that hold the server's certificate, with those that lead to its authority, and
/// its key.
#[derive(Clone, Debug)]
pub struct Files {
    pub cert: PathBuf,
    pub key: PathBuf,
}

/// What the files hold.
#[derive(PartialEq)]
struct Pem {
    cert: Vec<u8>,
    key: Vec<u8>,
}

impl Files {
    fn read(&self) -> Result<Pem> {
        let read = |path: &PathBuf| {
            std::fs::read(path).with_context(|| format!("cannot read {}", path.display()))
        };
        Ok(Pem { cert: read(&self.cert)?, key: read(&self.key)? })
    }

    pub fn open(self) -> Result<Certificate> {
        let pem = self.read()?;
        Ok(Certificate { acceptor: pem.acceptor()?, files: self, pem })
    }
}

impl Pem {
    fn acceptor(&self) -> Result<TlsAcceptor> {
        let chain = rustls_pemfile::certs(&mut self.cert.as_slice()).collect::<Result<Vec<_>, _>>();
        let chain = chain.context("the certificate file is not valid")?;
        ensure!(!chain.is_empty(), "there is no certificate in the certificate file");
        let key = rustls_pemfile::private_key(&mut self.key.as_slice())
            .context("the key file is not valid")?
            .context("there is no key in the key file that can be used without a password")?;
        let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
        let mut config = ServerConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()?
            .with_no_client_auth()
            .with_single_cert(chain, key)
            .context("the certificate and the key cannot be used together")?;
        config.alpn_protocols = vec![b"http/1.1".to_vec()];
        Ok(Arc::new(config).into())
    }
}

/// The certificate that is in use.
pub struct Certificate {
    files: Files,
    pem: Pem,
    acceptor: TlsAcceptor,
}

impl Certificate {
    /// Takes up what the files hold now. Until both belong together, the old certificate stays.
    fn renew(&mut self) -> Result<()> {
        let pem = self.files.read()?;
        if pem != self.pem {
            self.acceptor = pem.acceptor()?;
            self.pem = pem;
            tracing::info!("the server's certificate was renewed");
        }
        Ok(())
    }

    pub fn listen(self, tcp: TcpListener) -> Listener {
        Listener { tcp, certificate: self, renewal: interval(RENEWAL), arriving: JoinSet::new() }
    }
}

pub struct Listener {
    tcp: TcpListener,
    certificate: Certificate,
    renewal: Interval,
    /// Clients that are agreeing on a connection, so that a slow one holds up nobody else.
    arriving: JoinSet<Option<(TlsStream<TcpStream>, SocketAddr)>>,
}

impl serve::Listener for Listener {
    type Io = TlsStream<TcpStream>;
    type Addr = SocketAddr;

    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        loop {
            tokio::select! {
                (stream, peer) = serve::Listener::accept(&mut self.tcp) => {
                    // An answer right after the handshake would else wait for the client, 40 ms.
                    let _ = stream.set_nodelay(true);
                    let agreed = timeout(HANDSHAKE, self.certificate.acceptor.accept(stream));
                    self.arriving.spawn(async move {
                        match agreed.await {
                            Ok(Ok(stream)) => return Some((stream, peer)),
                            Ok(Err(error)) => tracing::debug!(%peer, "no TLS connection: {error}"),
                            Err(_) => tracing::debug!(%peer, "no TLS connection in time"),
                        }
                        None
                    });
                }
                Some(arrived) = self.arriving.join_next() => {
                    if let Ok(Some(client)) = arrived {
                        return client;
                    }
                }
                _ = self.renewal.tick() => {
                    if let Err(error) = self.certificate.renew() {
                        tracing::warn!("the server keeps its old certificate: {error:#}");
                    }
                }
            }
        }
    }

    fn local_addr(&self) -> io::Result<SocketAddr> {
        self.tcp.local_addr()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_renewed_certificate_is_taken_up() {
        let folder = tempfile::tempdir().unwrap();
        let at = |name: &str| folder.path().join(name);
        let make = |name: &str| {
            let made = std::process::Command::new("openssl")
                .args("req -x509 -nodes -newkey ec -pkeyopt ec_paramgen_curve:P-256".split(' '))
                .args(["-days", "1", "-subj", "/CN=localhost", "-keyout"])
                .arg(at(&format!("{name}.key")))
                .arg("-out")
                .arg(at(&format!("{name}.crt")))
                .output();
            assert!(made.unwrap().status.success());
        };
        let copy = |from: &str, to: &str| std::fs::copy(at(from), at(to)).unwrap();
        make("old");
        make("new");
        copy("old.crt", "cert");
        copy("old.key", "key");
        let mut used = Files { cert: at("cert"), key: at("key") }.open().unwrap();
        used.renew().unwrap();
        // The key is not there yet.
        copy("new.crt", "cert");
        let error = format!("{:#}", used.renew().unwrap_err());
        assert!(error.contains("cannot be used together"), "{error}");
        assert!(used.pem.cert == std::fs::read(at("old.crt")).unwrap());
        copy("new.key", "key");
        used.renew().unwrap();
        assert!(used.pem.cert == std::fs::read(at("new.crt")).unwrap());
        assert!(Files { cert: at("cert"), key: at("cert") }.open().is_err());
    }
}
