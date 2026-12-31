//! Encrypts what a palace stores, with a key that the database never sees.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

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
/// The first form of encryption did not say where a text belongs, so that one could take the place
/// of another.
const LOOSE: &str = "aes-256-gcm";
const BOUND: &str = "aes-256-gcm-bound";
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
    proofs: hmac::Key,
    palace: String,
    /// Whether every text only opens in its own place.
    bound: bool,
    /// What is wrong with the stored data as a whole, by the part that it is about.
    alarms: Mutex<BTreeMap<String, String>>,
}

/// The end of an encrypted text, which no other text has.
pub fn tail(sealed: &str) -> &str {
    sealed.get(sealed.len().saturating_sub(24)..).unwrap_or(sealed)
}

/// A value in one fixed form. PostgreSQL may write a number in another way than it was given, and
/// orders the keys of objects itself.
pub fn canonical(value: &Value) -> Value {
    match value {
        Value::Number(n) => json!({"number": format!("{:?}", n.as_f64().unwrap_or_default())}),
        Value::Array(items) => items.iter().map(canonical).collect(),
        Value::Object(fields) => {
            let sorted: BTreeMap<&String, Value> =
                fields.iter().map(|(k, v)| (k, canonical(v))).collect();
            json!(sorted.into_iter().collect::<Vec<_>>())
        }
        other => other.clone(),
    }
}

/// The readable metadata of a drawer, to bind the rest to. The mark for escaped text is
/// left out, because it follows the text, and the text does not change without it.
fn labels(open: &Map<String, Value>) -> String {
    let mut open = open.clone();
    open.remove(crate::text::ESCAPE_FLAG);
    canonical(&Value::Object(open)).to_string()
}

fn text_place(place: &str) -> String {
    format!("{place}\0text")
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

/// Reads the key `name` from beside the keys of palaces, or makes it.
pub fn find_or_make(settings: &Settings, name: &str, make: bool) -> Result<Option<[u8; 32]>> {
    let path = default_file(settings, name);
    if !path.exists() {
        if !make {
            return Ok(None);
        }
        write_key(&path).with_context(|| format!("cannot write a key to {}", path.display()))?;
    }
    parse_key(&std::fs::read_to_string(&path)?, &path.display().to_string()).map(Some)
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
    fn new(key: &[u8; 32], salt: &[u8], palace: &str, bound: bool) -> Result<Self> {
        let data = derive(key, salt, "rustypalace data")?;
        let data = RandomizedNonceKey::new(&AES_256_GCM, &data).ok().context("bad key")?;
        let names = hmac::Key::new(hmac::HMAC_SHA256, &derive(key, salt, "rustypalace names")?);
        let proofs = hmac::Key::new(hmac::HMAC_SHA256, &derive(key, salt, "rustypalace proofs")?);
        let (palace, alarms) = (palace.to_owned(), Mutex::default());
        Ok(Self { data, names, proofs, palace, bound, alarms })
    }

    pub fn is_bound(&self) -> bool {
        self.bound
    }

    /// The name of this form of encryption, as it is recorded with the palace.
    pub fn cipher(&self) -> &'static str {
        if self.bound { BOUND } else { LOOSE }
    }

    /// Remembers what is wrong with a part of the palace, or that it is right again.
    pub fn alarm(&self, part: &str, what: Option<String>) {
        let mut alarms = self.alarms.lock().unwrap();
        match what {
            Some(what) => {
                if alarms.get(part) != Some(&what) {
                    tracing::warn!("{what}");
                }
                alarms.insert(part.to_owned(), what);
            }
            None => _ = alarms.remove(part),
        }
    }

    /// Forgets all alarms.
    pub fn silence(&self) {
        self.alarms.lock().unwrap().clear();
    }

    pub fn alarms(&self) -> Vec<String> {
        self.alarms.lock().unwrap().values().cloned().collect()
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
        let seal = Self::new(&find_key(settings, palace)?, &salt, palace, true)?;
        let record = seal.record(&hex::encode(salt))?;
        Ok((seal, record, made.then_some(path)))
    }

    /// Prepares a palace in the first form of encryption. Only tests make those now.
    #[doc(hidden)]
    pub fn first_form(settings: &Settings, palace: &str) -> Result<Value> {
        Self::new(&find_key(settings, palace)?, &[7; 16], palace, false)?.record(&"07".repeat(16))
    }

    fn record(&self, salt: &str) -> Result<Value> {
        Ok(json!({"cipher": self.cipher(), "salt": salt, "check": self.close("check", CHECK)?}))
    }

    /// The bound form of a palace in the first form, and what to record with it.
    pub fn upgraded(settings: &Settings, palace: &str, record: &Value) -> Result<(Self, Value)> {
        let salt = record["salt"].as_str().unwrap_or_default();
        let seal = Self::new(&find_key(settings, palace)?, &hex::decode(salt)?, palace, true)?;
        let record = seal.record(salt)?;
        Ok((seal, record))
    }

    /// Opens a palace that was created encrypted.
    pub fn open(settings: &Settings, palace: &str, record: &Value) -> Result<Self> {
        let bound = match record["cipher"].as_str() {
            Some(BOUND) => true,
            Some(LOOSE) => false,
            _ => bail!("this palace uses an unknown kind of encryption"),
        };
        ensure!(
            bound || !crate::ledger::was_bound(settings, palace),
            "this palace was put back to a state from before its encryption was upgraded. If you \
             restored a backup, delete the file {palace}.seen.json that lies beside your keys, and \
             upgrade it again"
        );
        let salt = hex::decode(record["salt"].as_str().unwrap_or_default())?;
        let seal = Self::new(&find_key(settings, palace)?, &salt, palace, bound)?;
        let check = seal.reveal("check", record["check"].as_str().unwrap_or_default());
        if !check.is_ok_and(|c| c == CHECK) {
            bail!("the key does not belong to this palace");
        }
        Ok(seal)
    }

    /// What must be the same when a text is opened: the palace, and the place it was stored at.
    fn setting(&self, place: &str) -> Aad<Vec<u8>> {
        Aad::from(match self.bound {
            true => [self.palace.as_bytes(), b"\0", place.as_bytes()].concat(),
            false => self.palace.clone().into_bytes(),
        })
    }

    fn close_bytes(&self, place: &str, plain: &[u8]) -> Result<Vec<u8>> {
        let mut bytes = plain.to_vec();
        let nonce = self.data.seal_in_place_append_tag(self.setting(place), &mut bytes);
        let nonce = nonce.ok().context("cannot encrypt")?;
        Ok([nonce.as_ref().as_slice(), &bytes].concat())
    }

    fn open_bytes(&self, place: &str, sealed: &[u8]) -> Result<Vec<u8>> {
        let damaged = "stored data cannot be decrypted; it was changed outside RustyPalace";
        let (nonce, body) = sealed.split_at_checked(NONCE_LEN).context(damaged)?;
        let nonce = Nonce::try_assume_unique_for_key(nonce).ok().context(damaged)?;
        let mut body = body.to_vec();
        let opened = self.data.open_in_place(nonce, self.setting(place), &mut body);
        let length = opened.ok().context(damaged)?.len();
        body.truncate(length);
        Ok(body)
    }

    /// Encrypts text that belongs at `place`. The place is not secret. It names the row and the
    /// column, and everything readable in the row that must not be changed.
    pub fn close(&self, place: &str, text: &str) -> Result<String> {
        let sealed = self.close_bytes(place, text.as_bytes())?;
        Ok(format!("{MARK}{}", STANDARD_NO_PAD.encode(sealed)))
    }

    /// Decrypts text. All text in an encrypted palace has the mark, because only a new palace can be
    /// encrypted. So text without it was put there by somebody who does not have the key.
    pub fn reveal(&self, place: &str, text: &str) -> Result<String> {
        let sealed = text.strip_prefix(MARK).context(FOREIGN)?;
        let sealed = STANDARD_NO_PAD.decode(sealed).context("stored text is damaged")?;
        String::from_utf8(self.open_bytes(place, &sealed)?).context("stored text is damaged")
    }

    /// A name that is always the same for the same text, and that says nothing without the key.
    pub fn digest(&self, text: &str) -> String {
        hex::encode(hmac::sign(&self.names, text.as_bytes()))
    }

    /// Shows that `text` comes from somebody with the key. `kind` says what it is about.
    pub fn proof(&self, kind: &str, text: &str) -> [u8; 32] {
        let message = [kind.as_bytes(), b"\0", text.as_bytes()].concat();
        hmac::sign(&self.proofs, &message).as_ref().try_into().expect("SHA-256 has 32 bytes")
    }

    pub fn close_value(&self, place: &str, value: &Value) -> Result<Value> {
        Ok(json!({ SEALED: self.close(place, &value.to_string())? }))
    }

    pub fn reveal_value(&self, place: &str, value: &Value) -> Result<Value> {
        match value[SEALED].as_str() {
            Some(sealed) => Ok(serde_json::from_str(&self.reveal(place, sealed)?)?),
            None => bail!(FOREIGN),
        }
    }

    /// Encrypts the metadata that PostgreSQL does not need. The rest is bound to it, so that the
    /// sealed part only opens beside the labels that it was stored with.
    pub fn close_metadata(&self, place: &str, meta: Value) -> Result<Value> {
        let Value::Object(meta) = meta else { return Ok(meta) };
        let (mut open, secret): (Map<_, _>, Map<_, _>) =
            meta.into_iter().partition(|(k, _)| READABLE.contains(&k.as_str()));
        if self.bound || !secret.is_empty() {
            let place = format!("{place}\0{}", labels(&open));
            let sealed = self.close(&place, &Value::Object(secret).to_string())?;
            open.insert(SEALED.into(), sealed.into());
        }
        Ok(Value::Object(open))
    }

    pub fn reveal_metadata(&self, place: &str, mut meta: Value) -> Result<Value> {
        let sealed = meta.as_object_mut().and_then(|m| m.remove(SEALED));
        let open = meta.as_object_mut().context(FOREIGN)?;
        ensure!(open.keys().all(|k| Self::is_readable(k)), FOREIGN);
        match sealed.as_ref().and_then(Value::as_str) {
            Some(sealed) => {
                let place = format!("{place}\0{}", labels(open));
                open.extend(serde_json::from_str::<Map<String, Value>>(
                    &self.reveal(&place, sealed)?,
                )?);
            }
            None => ensure!(!self.bound, FOREIGN),
        }
        Ok(meta)
    }

    /// Encrypts a drawer whose text and metadata are already in the form that is stored.
    pub fn close_drawer(&self, place: &str, text: &str, meta: Value) -> Result<(String, Value)> {
        let text = self.close(&text_place(place), text)?;
        Ok((text, self.close_metadata(place, meta)?))
    }

    pub fn reveal_drawer(&self, place: &str, text: &str, meta: Value) -> Result<(String, Value)> {
        let text = self.reveal(&text_place(place), text);
        let both = text.and_then(|text| Ok((text, self.reveal_metadata(place, meta)?)));
        both.with_context(|| format!("cannot open {place}"))
    }

    pub fn close_vector(&self, place: &str, vector: &[f32]) -> Result<Vec<u8>> {
        let bytes: Vec<u8> = vector.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.close_bytes(&format!("{place}\0vector"), &bytes)
    }

    pub fn reveal_vector(&self, place: &str, sealed: &[u8]) -> Result<Vec<f32>> {
        let bytes = self.open_bytes(&format!("{place}\0vector"), sealed);
        let bytes = bytes.with_context(|| format!("cannot open {place}"))?;
        Ok(bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
    }

    /// The sealed part of stored metadata.
    pub fn sealed_part(meta: &Value) -> &str {
        meta[SEALED].as_str().unwrap_or_default()
    }

    pub fn is_readable(field: &str) -> bool {
        READABLE.contains(&field)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seal(key: u8, salt: &[u8], palace: &str) -> Seal {
        Seal::new(&[key; 32], salt, palace, true).unwrap()
    }

    #[test]
    fn sealed_text_opens_only_with_its_key_and_in_its_place() {
        let ours = seal(1, b"salt", "a");
        let closed = ours.close("here", "the plan").unwrap();
        assert!(!closed.contains("plan") && closed != ours.close("here", "the plan").unwrap());
        assert_eq!(ours.reveal("here", &closed).unwrap(), "the plan");
        assert!(ours.reveal("there", &closed).is_err());
        let first = Seal::new(&[1; 32], b"salt", "a", false).unwrap();
        for other in [seal(2, b"salt", "a"), seal(1, b"other", "a"), seal(1, b"salt", "b"), first] {
            assert!(other.reveal("here", &closed).is_err());
        }
        assert!(ours.reveal("here", &closed[..closed.len() - 4]).is_err());
        assert!(ours.reveal("here", "the plan").is_err());
        assert!(ours.reveal_value("here", &json!({"who": "Ana"})).is_err());
    }

    #[test]
    fn metadata_opens_only_beside_its_labels() {
        let seal = seal(1, b"salt", "a");
        let meta = json!({
            "wing": "w", "entities": "Ana;Bo", "anything_new": 1, "chunk_index": 0,
            "source_mtime": 1e17,
        });
        let closed = seal.close_metadata("d", meta.clone()).unwrap();
        assert_eq!(closed["wing"], "w");
        assert!(closed["entities"].is_null() && closed["anything_new"].is_null());
        assert_eq!(seal.reveal_metadata("d", closed.clone()).unwrap(), meta);
        assert!(seal.reveal_metadata("e", closed.clone()).is_err());
        assert!(seal.reveal_metadata("d", meta).is_err());
        // PostgreSQL writes this number without an exponent.
        let mut same = closed.clone();
        same["source_mtime"] = json!(100_000_000_000_000_000_u64);
        assert!(seal.reveal_metadata("d", same).is_ok());
        for (field, value) in
            [("wing", json!("x")), ("chunk_index", json!("0")), ("room", json!("r"))]
        {
            let mut moved = closed.clone();
            moved[field] = value;
            assert!(seal.reveal_metadata("d", moved).is_err(), "{field}");
        }
        let open = json!({"wing": "w", "chunk_index": 0});
        assert!(seal.reveal_metadata("d", open.clone()).is_err());
        let closed = seal.close_metadata("d", open.clone()).unwrap();
        assert_eq!(seal.reveal_metadata("d", closed).unwrap(), open);
        let first = Seal::new(&[1; 32], b"salt", "a", false).unwrap();
        assert_eq!(first.reveal_metadata("d", open.clone()).unwrap(), open);
    }
}
