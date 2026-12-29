//! Encrypts what a palace stores, with a key that the database never sees.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use aws_lc_rs::aead::{AES_256_GCM, Aad, NONCE_LEN, Nonce, RandomizedNonceKey};
use aws_lc_rs::{hkdf, hmac};
use base64::Engine;
use base64::engine::general_purpose::{GeneralPurpose, GeneralPurposeConfig};
use base64::engine::{DecodePaddingMode, general_purpose::STANDARD_NO_PAD};
use serde_json::{Map, Value, json};

use crate::config::Settings;

/// Starts every encrypted text.
const MARK: &str = "rpenc1:";
/// Holds the encrypted part of a drawer's metadata.
const SEALED: &str = "_sealed";
const CHECK: &str = "rustypalace";
const FOREIGN: &str = "this palace is encrypted, but something in it is not; it was changed \
    outside RustyPalace";

/// Metadata that stays readable, because PostgreSQL filters, sorts and counts by it. Everything
/// else is encrypted, also fields that a later version adds.
const READABLE: &[&str] = &[
    "adapter_name",
    "added_by",
    "agent",
    "authored_at",
    "chunk_index",
    "chunk_total",
    "convo_chunker_version",
    "date",
    "extract_mode",
    "filed_at",
    "general_extractor_version",
    "hall",
    "id_recipe",
    "ingest_mode",
    "is_sentinel",
    "last_modified",
    "normalize_version",
    "ocr_version",
    "parent_drawer_id",
    "parent_entry_id",
    "query_name",
    "room",
    "row_hash",
    "session_id",
    "source_file",
    "source_fingerprint",
    "source_mtime",
    "source_session",
    "timestamp",
    "type",
    "wing",
    crate::text::ESCAPE_FLAG,
];

/// Encrypts with AES-256-GCM. Each palace derives its own keys from the user's key.
pub struct Seal {
    data: RandomizedNonceKey,
    names: hmac::Key,
    palace: String,
}

struct Length(usize);

impl hkdf::KeyType for Length {
    fn len(&self) -> usize {
        self.0
    }
}

fn derive(key: &[u8; 32], salt: &[u8], purpose: &str) -> Result<[u8; 32]> {
    let mut out = [0; 32];
    let secret = hkdf::Salt::new(hkdf::HKDF_SHA256, salt).extract(key);
    let info = [purpose.as_bytes()];
    let derived = secret.expand(&info, Length(32)).and_then(|o| o.fill(&mut out));
    derived.ok().context("cannot derive a key")?;
    Ok(out)
}

/// Decodes hexadecimal or base64 of any kind. Line breaks are ignored.
pub fn decode_bytes(text: &str) -> Option<Vec<u8>> {
    let text: String = text.chars().filter(|c| !c.is_whitespace()).collect();
    if let Some(hex) = text.strip_prefix("\\x") {
        return hex::decode(hex).ok();
    }
    if text.len().is_multiple_of(2) && text.bytes().all(|b| b.is_ascii_hexdigit()) {
        return hex::decode(text).ok();
    }
    let config =
        GeneralPurposeConfig::new().with_decode_padding_mode(DecodePaddingMode::Indifferent);
    let engine = GeneralPurpose::new(&base64::alphabet::STANDARD, config);
    engine.decode(text.replace('-', "+").replace('_', "/")).ok()
}

/// The place of a palace's key, unless the user names another.
fn default_file(settings: &Settings, palace: &str) -> PathBuf {
    settings.state_dir().join("keys").join(format!("{palace}.key"))
}

fn parse_key(text: &str, from: &str) -> Result<[u8; 32]> {
    let key = decode_bytes(text).and_then(|k| k.try_into().ok());
    key.with_context(|| format!("{from} must hold 32 bytes in hexadecimal or base64"))
}

/// Finds the user's key: in the environment, in the named file, or in the usual one.
fn find_key(settings: &Settings, palace: &str) -> Result<[u8; 32]> {
    if let Some(text) = std::env::var("RUSTYPALACE_PALACE_KEY").ok().filter(|k| !k.is_empty()) {
        return parse_key(&text, "RUSTYPALACE_PALACE_KEY");
    }
    let named = settings.palace_key_file.clone();
    let path = named.unwrap_or_else(|| default_file(settings, palace));
    let text = std::fs::read_to_string(&path).with_context(|| {
        format!(
            "this palace is encrypted, and its key cannot be read from {}. Name the file with \
             --palace-key-file, or put the key in RUSTYPALACE_PALACE_KEY",
            path.display()
        )
    })?;
    parse_key(&text, &path.display().to_string())
}

/// Writes a new key that only this user can read. Never replaces a file.
fn write_key(path: &Path) -> Result<()> {
    use std::io::Write;
    if let Some(folder) = path.parent() {
        std::fs::create_dir_all(folder)?;
    }
    let mut key = [0; 32];
    aws_lc_rs::rand::fill(&mut key).ok().context("no random numbers")?;
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    let mut file = options.open(path)?;
    writeln!(file, "{}", hex::encode(key))?;
    file.sync_all()?;
    Ok(())
}

/// Checks a palace that the database says is not encrypted. If this machine made a key for it, the
/// record was removed, and trusting that would let the database pass off any text as the palace's.
pub fn check_open(settings: &Settings, palace: &str) -> Result<()> {
    let path = default_file(settings, palace);
    ensure!(
        !path.exists(),
        "there is a key for this palace in {}, but the database says that it is not encrypted. If \
         you made the palace again without encryption, move that file away",
        path.display()
    );
    if settings.palace_key_file.is_some() {
        tracing::warn!("a palace key was named, but this palace is not encrypted");
    }
    Ok(())
}

impl Seal {
    fn new(key: &[u8; 32], salt: &[u8], palace: &str) -> Result<Self> {
        let data = derive(key, salt, "rustypalace data")?;
        let data = RandomizedNonceKey::new(&AES_256_GCM, &data).ok().context("bad key")?;
        let names = hmac::Key::new(hmac::HMAC_SHA256, &derive(key, salt, "rustypalace names")?);
        Ok(Self { data, names, palace: palace.to_owned() })
    }

    /// Prepares a new palace, making a key if there is none. Returns what to record with the
    /// palace, and the file of a new key.
    pub fn create(settings: &Settings, palace: &str) -> Result<(Self, Value, Option<PathBuf>)> {
        let path =
            settings.palace_key_file.clone().unwrap_or_else(|| default_file(settings, palace));
        let given = std::env::var("RUSTYPALACE_PALACE_KEY").is_ok_and(|k| !k.is_empty());
        let made = !given && !path.exists();
        if made {
            write_key(&path)
                .with_context(|| format!("cannot write a key to {}", path.display()))?;
        }
        let mut salt = [0; 16];
        aws_lc_rs::rand::fill(&mut salt).ok().context("no random numbers")?;
        let seal = Self::new(&find_key(settings, palace)?, &salt, palace)?;
        let record = json!({
            "cipher": "aes-256-gcm", "salt": hex::encode(salt), "check": seal.close(CHECK)?,
        });
        Ok((seal, record, made.then_some(path)))
    }

    /// Opens a palace that was created encrypted.
    pub fn open(settings: &Settings, palace: &str, record: &Value) -> Result<Self> {
        ensure!(
            record["cipher"] == "aes-256-gcm",
            "this palace uses an unknown kind of encryption"
        );
        let salt = hex::decode(record["salt"].as_str().unwrap_or_default())?;
        let seal = Self::new(&find_key(settings, palace)?, &salt, palace)?;
        let check = seal.reveal(record["check"].as_str().unwrap_or_default());
        if !check.is_ok_and(|c| c == CHECK) {
            bail!("the key does not belong to this palace");
        }
        Ok(seal)
    }

    fn close_bytes(&self, plain: &[u8]) -> Result<Vec<u8>> {
        let mut bytes = plain.to_vec();
        let aad = Aad::from(self.palace.as_bytes());
        let nonce = self.data.seal_in_place_append_tag(aad, &mut bytes);
        let nonce = nonce.ok().context("cannot encrypt")?;
        Ok([nonce.as_ref().as_slice(), &bytes].concat())
    }

    fn open_bytes(&self, sealed: &[u8]) -> Result<Vec<u8>> {
        let damaged = "stored data cannot be decrypted; it was changed outside RustyPalace";
        let (nonce, body) = sealed.split_at_checked(NONCE_LEN).context(damaged)?;
        let nonce = Nonce::try_assume_unique_for_key(nonce).ok().context(damaged)?;
        let mut body = body.to_vec();
        let aad = Aad::from(self.palace.as_bytes());
        let length = self.data.open_in_place(nonce, aad, &mut body).ok().context(damaged)?.len();
        body.truncate(length);
        Ok(body)
    }

    pub fn close(&self, text: &str) -> Result<String> {
        Ok(format!("{MARK}{}", STANDARD_NO_PAD.encode(self.close_bytes(text.as_bytes())?)))
    }

    /// Decrypts text. All text in an encrypted palace has the mark, because only a new palace can be
    /// encrypted. So text without it was put there by somebody who does not have the key.
    pub fn reveal(&self, text: &str) -> Result<String> {
        let sealed = text.strip_prefix(MARK).context(FOREIGN)?;
        let sealed = STANDARD_NO_PAD.decode(sealed).context("stored text is damaged")?;
        String::from_utf8(self.open_bytes(&sealed)?).context("stored text is damaged")
    }

    pub fn close_vector(&self, vector: &[f32]) -> Result<Vec<u8>> {
        let bytes: Vec<u8> = vector.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.close_bytes(&bytes)
    }

    pub fn reveal_vector(&self, sealed: &[u8]) -> Result<Vec<f32>> {
        let bytes = self.open_bytes(sealed)?;
        Ok(bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
    }

    /// A name that is always the same for the same text, and that says nothing without the key.
    pub fn digest(&self, text: &str) -> String {
        hex::encode(hmac::sign(&self.names, text.as_bytes()))
    }

    pub fn close_value(&self, value: &Value) -> Result<Value> {
        Ok(json!({ SEALED: self.close(&value.to_string())? }))
    }

    pub fn reveal_value(&self, value: Value) -> Result<Value> {
        match value[SEALED].as_str() {
            Some(sealed) => Ok(serde_json::from_str(&self.reveal(sealed)?)?),
            None => bail!(FOREIGN),
        }
    }

    /// Encrypts the metadata that PostgreSQL does not need.
    pub fn close_metadata(&self, meta: Value) -> Result<Value> {
        let Value::Object(meta) = meta else { return Ok(meta) };
        let (mut open, secret): (Map<_, _>, Map<_, _>) =
            meta.into_iter().partition(|(k, _)| READABLE.contains(&k.as_str()));
        if !secret.is_empty() {
            open.insert(SEALED.into(), self.close(&Value::Object(secret).to_string())?.into());
        }
        Ok(Value::Object(open))
    }

    pub fn reveal_metadata(&self, mut meta: Value) -> Result<Value> {
        let sealed = meta.as_object_mut().and_then(|m| m.remove(SEALED));
        let open = meta.as_object().into_iter().flatten().all(|(k, _)| Self::is_readable(k));
        ensure!(open, FOREIGN);
        if let Some(sealed) = sealed.as_ref().and_then(Value::as_str) {
            let secret: Map<String, Value> = serde_json::from_str(&self.reveal(sealed)?)?;
            meta.as_object_mut().expect("it held the sealed part").extend(secret);
        }
        Ok(meta)
    }

    pub fn is_readable(field: &str) -> bool {
        READABLE.contains(&field)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sealed_text_opens_only_with_its_key_and_palace() {
        let seal = Seal::new(&[1; 32], b"salt", "a").unwrap();
        let closed = seal.close("the plan").unwrap();
        assert!(!closed.contains("plan") && closed != seal.close("the plan").unwrap());
        assert_eq!(seal.reveal(&closed).unwrap(), "the plan");
        for other in [
            Seal::new(&[2; 32], b"salt", "a"),
            Seal::new(&[1; 32], b"other", "a"),
            Seal::new(&[1; 32], b"salt", "b"),
        ] {
            assert!(other.unwrap().reveal(&closed).is_err());
        }
        assert!(seal.reveal(&closed[..closed.len() - 4]).is_err());
        assert!(seal.reveal("the plan").is_err());
        assert!(seal.reveal_value(json!({"who": "Ana"})).is_err());
    }

    #[test]
    fn only_known_metadata_stays_readable() {
        let seal = Seal::new(&[1; 32], b"salt", "a").unwrap();
        let meta = json!({"wing": "w", "entities": "Ana;Bo", "anything_new": 1});
        let closed = seal.close_metadata(meta.clone()).unwrap();
        assert_eq!(closed["wing"], "w");
        assert!(closed["entities"].is_null() && closed["anything_new"].is_null());
        assert_eq!(seal.reveal_metadata(closed).unwrap(), meta);
        assert!(seal.reveal_metadata(meta).is_err());
        let open = json!({"wing": "w", "chunk_index": 0});
        assert_eq!(seal.reveal_metadata(open.clone()).unwrap(), open);
    }
}
