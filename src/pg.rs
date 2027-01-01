//! Connections: pooling, TLS and the notification listener.

use std::net::IpAddr;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use deadpool_postgres::{Hook, HookError, Manager, ManagerConfig, Pool, RecyclingMethod, Runtime};
use tokio::sync::Notify;
use tokio_postgres::config::{Host, SslMode};
use tokio_postgres::tls::MakeTlsConnect;
use tokio_postgres::{AsyncMessage, Config, Socket};
use tokio_postgres_rustls::MakeRustlsConnect;

use crate::config::Settings;

pub const CHANNEL: &str = "rustypalace_events";

/// Parses a DSN. `verify-ca` and `verify-full` are accepted as `require`, because every TLS
/// connection made here checks the server certificate and host name. Without an `sslmode`,
/// connections that stay on this machine skip TLS: Debian's packages turn it on with a
/// self-signed certificate, which could never pass that check. As in PostgreSQL's own programs,
/// `PGPASSWORD` stands in for a password that is left out.
pub fn parse_dsn(dsn: &str) -> Result<Config> {
    let chosen = dsn.contains("sslmode");
    let dsn = dsn.replace("sslmode=verify-full", "sslmode=require");
    let dsn = dsn.replace("sslmode=verify-ca", "sslmode=require");
    // The parse error can quote the string, which may hold a password.
    let Ok(mut config) = dsn.parse::<Config>() else {
        bail!("the PostgreSQL connection string is not valid");
    };
    if !chosen && is_local(&config) {
        config.ssl_mode(SslMode::Disable);
    }
    if config.get_user().is_none() {
        config.user(std::env::var("USER").unwrap_or_else(|_| "postgres".into()));
    }
    if config.get_password().is_none()
        && let Ok(password) = std::env::var("PGPASSWORD")
    {
        config.password(password);
    }
    if config.get_application_name().is_none() {
        config.application_name("rustypalace");
    }
    if config.get_connect_timeout().is_none() {
        config.connect_timeout(Duration::from_secs(15));
    }
    Ok(config)
}

fn is_local(config: &Config) -> bool {
    if !config.get_hostaddrs().is_empty() {
        return config.get_hostaddrs().iter().all(|a| a.is_loopback());
    }
    config.get_hosts().iter().all(|host| match host {
        Host::Tcp(name) => {
            name == "localhost" || name.parse::<IpAddr>().is_ok_and(|a| a.is_loopback())
        }
        #[cfg(unix)]
        Host::Unix(_) => true,
    })
}

#[derive(Clone)]
struct Tls(MakeRustlsConnect);

impl MakeTlsConnect<Socket> for Tls {
    type Stream = <MakeRustlsConnect as MakeTlsConnect<Socket>>::Stream;
    type TlsConnect = <MakeRustlsConnect as MakeTlsConnect<Socket>>::TlsConnect;
    type Error = <MakeRustlsConnect as MakeTlsConnect<Socket>>::Error;

    /// This is called even if the connection will not use TLS. The name is empty for a local
    /// socket, which never does, and an empty one would be refused.
    fn make_tls_connect(&mut self, host: &str) -> Result<Self::TlsConnect, Self::Error> {
        let host = if host.is_empty() { "localhost" } else { host };
        MakeTlsConnect::<Socket>::make_tls_connect(&mut self.0, host)
    }
}

fn tls(settings: &Settings) -> Result<Tls> {
    let mut roots = rustls::RootCertStore::empty();
    for cert in rustls_native_certs::load_native_certs().certs {
        let _ = roots.add(cert);
    }
    if let Some(path) = &settings.pg_ca_file {
        let pem = std::fs::read(path).with_context(|| format!("cannot read {}", path.display()))?;
        for cert in rustls_pemfile::certs(&mut pem.as_slice()) {
            roots.add(cert?)?;
        }
    }
    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let config = rustls::ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()?
        .with_root_certificates(roots)
        .with_no_client_auth();
    Ok(Tls(MakeRustlsConnect::new(config)))
}

/// Builds the pool. `palace_key` is set on each connection for the row-level security policies.
pub fn pool(settings: &Settings, palace_key: &str) -> Result<Pool> {
    let recycling = ManagerConfig { recycling_method: RecyclingMethod::Fast };
    let manager = Manager::from_config(parse_dsn(settings.dsn())?, tls(settings)?, recycling);
    let key = palace_key.to_owned();
    Ok(Pool::builder(manager)
        .max_size(settings.pool_max.max(1))
        .runtime(Runtime::Tokio1)
        .wait_timeout(Some(Duration::from_secs(30)))
        .create_timeout(Some(Duration::from_secs(20)))
        .post_create(Hook::async_fn(move |client, _| {
            let key = key.clone();
            Box::pin(async move {
                let sql = "SELECT set_config('rustypalace.palace', $1, false), \
                           set_config('TimeZone', 'UTC', false)";
                client.query(sql, &[&key]).await.map_err(HookError::Backend)?;
                Ok(())
            })
        }))
        .build()?)
}

/// Opens one connection to a database that may not be the palace's own.
pub async fn connect(dsn: &str, settings: &Settings) -> Result<tokio_postgres::Client> {
    let connected = parse_dsn(dsn)?.connect(tls(settings)?).await;
    let (client, connection) = connected.context("cannot connect to the database to read")?;
    tokio::spawn(async move {
        if let Err(error) = connection.await {
            tracing::debug!(%error, "the connection to the database that is read ended");
        }
    });
    Ok(client)
}

/// Wakes `notify` whenever any client appends an event. Reconnects until `notify` is dropped.
pub fn listen(settings: Settings, notify: Arc<Notify>) {
    let weak = Arc::downgrade(&notify);
    drop(notify);
    tokio::spawn(async move {
        while weak.strong_count() > 0 {
            if let Err(error) = listen_once(&settings, &weak).await {
                tracing::debug!(%error, "event listener stopped");
            }
            tokio::time::sleep(Duration::from_secs(5)).await;
        }
    });
}

async fn listen_once(settings: &Settings, notify: &std::sync::Weak<Notify>) -> Result<()> {
    let config = parse_dsn(settings.dsn())?;
    let (client, mut connection) = config.connect(tls(settings)?).await?;
    let weak = notify.clone();
    let mut pump = tokio::spawn(async move {
        while let Some(message) = std::future::poll_fn(|cx| connection.poll_message(cx)).await {
            match (message, weak.upgrade()) {
                (Ok(AsyncMessage::Notification(_)), Some(notify)) => notify.notify_waiters(),
                (Err(_), _) | (_, None) => break,
                _ => {}
            }
        }
    });
    client.batch_execute(&format!("LISTEN {CHANNEL}")).await?;
    loop {
        tokio::select! {
            _ = &mut pump => return Ok(()),
            _ = tokio::time::sleep(Duration::from_secs(30)) => {
                if notify.strong_count() == 0 {
                    pump.abort();
                    return Ok(());
                }
            }
        }
    }
}

pub fn quote_ident(name: &str) -> String {
    format!("\"{}\"", name.replace('"', "\"\""))
}

pub fn quote_literal(value: &str) -> String {
    if value.contains('\\') {
        return format!("E'{}'", value.replace('\\', "\\\\").replace('\'', "''"));
    }
    format!("'{}'", value.replace('\'', "''"))
}

/// Turns a failed connection into an error that says what to do about a rejected certificate.
pub fn explain(error: deadpool_postgres::PoolError) -> anyhow::Error {
    let error = anyhow::Error::from(error);
    let hint = if format!("{error:#}").contains("invalid peer certificate") {
        "cannot connect to PostgreSQL: its TLS certificate is not trusted. Name its certificate \
         authority with --pg-ca-file"
    } else {
        "cannot connect to PostgreSQL"
    };
    error.context(hint)
}

#[cfg(test)]
mod tests {
    use clap::Parser;
    use tokio::io::AsyncReadExt;

    use super::*;

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        settings: Settings,
    }

    #[test]
    fn only_local_connections_skip_tls() {
        for (dsn, mode) in [
            ("postgresql://u@localhost/d", SslMode::Disable),
            ("postgresql://u@[::1]/d", SslMode::Disable),
            ("host=/run/postgresql user=u", SslMode::Disable),
            ("host=localhost hostaddr=10.0.0.5 user=u", SslMode::Prefer),
            ("postgresql://u@localhost,db.example/d", SslMode::Prefer),
            ("postgresql://u@db.example/d", SslMode::Prefer),
            ("postgresql://u@localhost/d?sslmode=require", SslMode::Require),
            ("postgresql://u@db.example/d?sslmode=verify-full", SslMode::Require),
        ] {
            assert_eq!(parse_dsn(dsn).unwrap().get_ssl_mode(), mode, "{dsn}");
        }
    }

    #[tokio::test]
    async fn local_sockets_are_reached_without_tls() {
        let folder = tempfile::tempdir().unwrap();
        let server = tokio::net::UnixListener::bind(folder.path().join(".s.PGSQL.5432")).unwrap();
        let dsn = format!("host={} user=u password=p", folder.path().display());
        let settings = Cli::parse_from(["test"]).settings;
        let client = tokio::spawn(async move { connect(&dsn, &settings).await });
        let (mut stream, _) = server.accept().await.unwrap();
        let mut start = [0; 8];
        stream.read_exact(&mut start).await.unwrap();
        assert_eq!(start[4..], 196_608u32.to_be_bytes(), "protocol 3.0, not a request for TLS");
        drop(stream);
        assert!(client.await.unwrap().is_err());
    }
}
