//! Decrypts fields of a database while they are mined.

use std::str::FromStr;

use anyhow::{Context, Result, bail, ensure};
use aws_lc_rs::aead::{self, Aad, LessSafeKey, Nonce, UnboundKey};
use aws_lc_rs::cipher::{self, DecryptionContext, PaddedBlockDecryptingKey, UnboundCipherKey};
use aws_lc_rs::hmac;
use aws_lc_rs::iv::FixedLength;
use pgp::composed::{Deserializable, Message, SignedSecretKey};
use pgp::types::Password;

use crate::seal::decode_bytes;

/// The variable that holds the key when a field does not name another place.
const DEFAULT_KEY: &str = "RUSTYPALACE_FIELD_KEY";
/// AES-GCM adds a tag of this length.
const TAG: usize = 16;

enum Method {
    /// OpenPGP with a password, as pgcrypto's `pgp_sym_encrypt` makes.
    PgpPassword(Password),
    /// OpenPGP for a private key, as `pgp_pub_encrypt` makes.
    PgpKey(Box<SignedSecretKey>),
    /// Fernet, from Python's cryptography package: the signing key and the encryption key.
    Fernet([u8; 16], [u8; 16]),
    AesGcm(Vec<u8>),
    AesCbc(Vec<u8>),
}

/// A column and how to decrypt it.
pub struct Field {
    pub column: String,
    method: Method,
}

/// Splits `COLUMN=METHOD[:env:NAME|:file:PATH]`, without looking for the key.
pub fn split(spec: &str) -> Result<(&str, &str, &str)> {
    let form = "--decrypt takes COLUMN=METHOD, COLUMN=METHOD:env:NAME or COLUMN=METHOD:file:PATH";
    let (column, rest) = spec.split_once('=').context(form)?;
    let (method, place) = rest.split_once(':').unwrap_or((rest, ""));
    ensure!(!column.trim().is_empty(), form);
    ensure!(
        ["pgp", "fernet", "aes-gcm", "aes-cbc"].contains(&method),
        "cannot decrypt {method:?}; use pgp, fernet, aes-gcm or aes-cbc"
    );
    // The word after the method may be a key somebody typed by mistake, so it is not repeated.
    ensure!(place.is_empty() || place.starts_with("env:") || place.starts_with("file:"), form);
    Ok((column.trim(), method, place))
}

fn read_key(place: &str) -> Result<String> {
    if let Some(path) = place.strip_prefix("file:") {
        let text = std::fs::read_to_string(path);
        return text.with_context(|| format!("cannot read the key file {path}"));
    }
    let name = place.strip_prefix("env:").unwrap_or(DEFAULT_KEY);
    let key = std::env::var(name).ok().filter(|k| !k.is_empty());
    key.with_context(|| format!("the key is missing: set the variable {name}"))
}

/// AES keys are written in hexadecimal or base64, or as plain characters after `raw:`.
fn aes_key(text: &str) -> Result<Vec<u8>> {
    let text = text.trim();
    let key = match text.strip_prefix("raw:") {
        Some(raw) => Some(raw.as_bytes().to_vec()),
        None => decode_bytes(text),
    };
    let key = key.filter(|k| [16, 24, 32].contains(&k.len()));
    key.context("an AES key must be 16, 24 or 32 bytes, in hexadecimal or base64")
}

fn gcm(key: &[u8], nonce: &[u8], sealed: &[u8], tag: &[u8]) -> Option<Vec<u8>> {
    let algorithm = match key.len() {
        16 => &aead::AES_128_GCM,
        24 => &aead::AES_192_GCM,
        _ => &aead::AES_256_GCM,
    };
    let key = LessSafeKey::new(UnboundKey::new(algorithm, key).ok()?);
    let nonce = Nonce::try_assume_unique_for_key(nonce).ok()?;
    let mut body = [sealed, tag].concat();
    Some(key.open_in_place(nonce, Aad::empty(), &mut body).ok()?.to_vec())
}

fn cbc(key: &[u8], iv: &[u8], sealed: &[u8]) -> Option<Vec<u8>> {
    let algorithm = match key.len() {
        16 => &cipher::AES_128,
        24 => &cipher::AES_192,
        _ => &cipher::AES_256,
    };
    let key = UnboundCipherKey::new(algorithm, key).ok()?;
    let key = PaddedBlockDecryptingKey::cbc_pkcs7(key).ok()?;
    let iv = DecryptionContext::Iv128(FixedLength::<16>::try_from(iv).ok()?);
    let mut body = sealed.to_vec();
    Some(key.decrypt(&mut body, iv).ok()?.to_vec())
}

/// Reads `one:two:three`, each part encoded by itself, as many Node.js programs write it.
fn parts(value: &str) -> Option<Vec<Vec<u8>>> {
    value.contains(':').then(|| value.split(':').map(decode_bytes).collect())?
}

fn pgp_message(value: &str) -> Option<Message<'static>> {
    if value.trim_start().starts_with("-----BEGIN") {
        let reader = std::io::Cursor::new(value.trim_start().as_bytes().to_vec());
        return Some(Message::from_armor(reader).ok()?.0);
    }
    Message::from_bytes(std::io::Cursor::new(decode_bytes(value)?)).ok()
}

fn pgp_text(message: Message<'_>) -> Option<Vec<u8>> {
    let mut message = message;
    while message.is_compressed() {
        message = message.decompress().ok()?;
    }
    message.as_data_vec().ok()
}

impl Method {
    fn new(name: &str, key: &str) -> Result<Self> {
        Ok(match name {
            "pgp" if key.contains("BEGIN PGP PRIVATE KEY") => {
                let (key, _) = SignedSecretKey::from_string(key).ok().context("bad private key")?;
                Self::PgpKey(Box::new(key))
            }
            "pgp" => Self::PgpPassword(key.trim_end_matches(['\r', '\n']).into()),
            "fernet" => {
                let key = decode_bytes(key).filter(|k| k.len() == 32);
                let key = key.context("a Fernet key must be 32 bytes in base64")?;
                Self::Fernet(key[..16].try_into()?, key[16..].try_into()?)
            }
            "aes-gcm" => Self::AesGcm(aes_key(key)?),
            "aes-cbc" => Self::AesCbc(aes_key(key)?),
            _ => bail!("unknown method"),
        })
    }

    fn open(&self, value: &str) -> Option<Vec<u8>> {
        match self {
            Self::PgpPassword(password) => {
                pgp_text(pgp_message(value)?.decrypt_with_password(password).ok()?)
            }
            Self::PgpKey(key) => {
                pgp_text(pgp_message(value)?.decrypt(&Password::empty(), key).ok()?)
            }
            Self::Fernet(sign, encrypt) => {
                // A binary column holds the letters of the token.
                let token = match value.strip_prefix("\\x") {
                    Some(hex) => String::from_utf8(hex::decode(hex).ok()?).ok()?,
                    None => value.to_owned(),
                };
                let token = decode_bytes(&token)?;
                // Version, time (8 bytes), IV (16), text, signature (32).
                if token.len() < 57 || token[0] != 0x80 {
                    return None;
                }
                let (body, signature) = token.split_at(token.len() - 32);
                let sign = hmac::Key::new(hmac::HMAC_SHA256, sign);
                hmac::verify(&sign, body, signature).ok()?;
                cbc(encrypt, &body[9..25], &body[25..])
            }
            Self::AesGcm(key) => {
                if let Some(p) = parts(value) {
                    let [nonce, a, b] = p.as_slice() else { return None };
                    // A wrong order fails the check of the tag, so both can be tried.
                    return gcm(key, nonce, b, a).or_else(|| gcm(key, nonce, a, b));
                }
                let bytes = decode_bytes(value)?;
                let (nonce, rest) = bytes.split_at_checked(12)?;
                let (text, tag) = rest.split_at_checked(rest.len().checked_sub(TAG)?)?;
                gcm(key, nonce, text, tag).or_else(|| {
                    let (tag, text) = rest.split_at(TAG);
                    gcm(key, nonce, text, tag)
                })
            }
            Self::AesCbc(key) => {
                if let Some(p) = parts(value) {
                    let [iv, text] = p.as_slice() else { return None };
                    return cbc(key, iv, text);
                }
                let bytes = decode_bytes(value)?;
                let (iv, text) = bytes.split_at_checked(16)?;
                cbc(key, iv, text)
            }
        }
    }
}

impl FromStr for Field {
    type Err = anyhow::Error;

    fn from_str(spec: &str) -> Result<Self> {
        let (column, method, place) = split(spec)?;
        let key = read_key(place).with_context(|| format!("column {column}"))?;
        let method = Method::new(method, &key).with_context(|| format!("column {column}"))?;
        Ok(Self { column: column.to_owned(), method })
    }
}

impl Field {
    /// Returns `None` when the key is wrong or the value was encrypted in another way.
    pub fn open(&self, value: &str) -> Option<String> {
        String::from_utf8(self.method.open(value)?).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The same text encrypted by Python's cryptography, Node.js and pgcrypto with throwaway keys:
    /// a name, the method, the key and the value.
    const VECTORS: &[(&str, &str, &str, &str)] = &[
        (
            "fernet",
            "fernet",
            "puKYMYdMwB9QR7xbQOkKJQ_VzxALaJPg14sOwf5SXPk=",
            "gAAAAABrMvsS1-1yBOmJcfhCdVlXNueOmzdtSb_QSgfqDg0HCS6OOdtutzO9AMLLhYSvhD8jDQbtNFiDL4FJZustiADLWBkrmw==",
        ),
        (
            "fernet in bytea",
            "fernet",
            "puKYMYdMwB9QR7xbQOkKJQ_VzxALaJPg14sOwf5SXPk=",
            "\\x67414141414142724d767353312d3179424f6d4a6366684364566c584e75654f6d7a647453625f5153676671446730484353364f4f647475747a4f39414d4c4c685953766844386a445162744e4669444c34464a5a7573746941444c57426b726d773d3d",
        ),
        (
            "gcm bytea",
            "aes-gcm",
            "372f7baea2896121edd24eab002ce9173b839ede67c4544019451f816d25be13",
            "\\x22fb12bd0446777c01bdb1ed06282274ac6a68c224b245386570ca07fb1afe7d0d5ae61008beda375711",
        ),
        (
            "gcm 128 base64",
            "aes-gcm",
            "SE4IioktnA5/4yVtK1OOZw==",
            "IvsSvQRGd3wBvbHt9fd+QHNpp+JxEAgE7dC+zItzDg59dZU2QsguCNbV",
        ),
        (
            "cbc base64",
            "aes-cbc",
            "f62ba2df1e592cd6a3685d2a6b659e3e14f5cd2a1bc682c1f6220f28ec23228d",
            "cv3yO5Rr3fZ3otrE7xO+Duldw1MgKGzh8k9HNxm3ABk=",
        ),
        (
            "cbc parts",
            "aes-cbc",
            "f62ba2df1e592cd6a3685d2a6b659e3e14f5cd2a1bc682c1f6220f28ec23228d",
            "72fdf23b946bddf677a2dac4ef13be0e:e95dc35320286ce1f24f473719b70019",
        ),
        (
            "node iv:tag:text",
            "aes-gcm",
            "43d239581aa7ec6ee9c5e1f14d65dc85c9f19857b2292acea537b22295a7abd5",
            "a9e25def5a5b53f06fcbc2ea:e675c11417259ae1eba8c345eb00856a:4c64ce655de4ae1ed759ab1db914",
        ),
        (
            "node iv+tag+text",
            "aes-gcm",
            "43d239581aa7ec6ee9c5e1f14d65dc85c9f19857b2292acea537b22295a7abd5",
            "qeJd71pbU/Bvy8Lq5nXBFBclmuHrqMNF6wCFakxkzmVd5K4e11mrHbkU",
        ),
        (
            "pgcrypto",
            "pgp",
            "open sesame",
            "\\xc30d04070302ea9f8227bf27e69f79d23f01490e4113ee268d1f857de77ea900a33b896001f8b1aba220705950d80c9e721aadb395d0d95f9a65dcd369acc49ff0014278cc54ca2ee7e450468988afd5",
        ),
        (
            "pgcrypto aes256 compressed",
            "pgp",
            "open sesame",
            "\\xc30d04090302035391d71c33268273d244015d7fbbdd1c508a195321d093f0446661c0a02a6b5aca1935d76a936f55651925781272856cb6757d03d8e479c9dcee1d8cf96582514b1cbf26282093e7018bba375444",
        ),
        (
            "pgcrypto public key",
            "pgp",
            "-----BEGIN PGP PRIVATE KEY BLOCK-----\n\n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\nMenDB84KSDZeVoZCUwRBdEKTPp++\n=pTZa\n-----END PGP PRIVATE KEY BLOCK-----\n",
            "-----BEGIN PGP MESSAGE-----\n\nwcBMA+3llKN++HiMAQf/UDFuTO6JCBKqCQQnbFvw8q9EhH1ECqEBMT5502c6NqNM5aMaXLesTgUu\nF8YD/extPBUtBosW+xi2+4Ir7VkjK5Gzi4pn5RiOJziT3QoD7cl3cBoBysga0lg3pMCmAZgFiaL3\nOLyIXRsXf9AS4+RqCOB3G8XeX/YiTPrZ/KYvpXB0d3BuiIT7u+5ecOeDOJKxd8uq4WVOA0+9w1BI\nn77EIOhN+DF3bfW2IZckosnD8Kw9j1yvAl3WtgdppoqnzlIYxXQS+XD1zYlauQ4JByTE+BbZI5wz\nU8YBsT4R6TGh07iX66EFWjGIANt3CZCd8mMbODMqF/ZLGJc5d2/mdrlYatI/ASUSoYQqNiNWVGYJ\nLXcJ1HhopkE1LfpxkmvhuXeeNqbPYOa1/CuzJFBdLgw5cHXSjma98FwAicSPfPRFW79A\n=VaK6\n-----END PGP MESSAGE-----",
        ),
    ];

    fn open(method: &str, key: &str, value: &str) -> Option<String> {
        Field { column: "c".into(), method: Method::new(method, key).unwrap() }.open(value)
    }

    #[test]
    fn values_from_other_programs_open() {
        for (name, method, key, value) in VECTORS {
            assert_eq!(open(method, key, value).as_deref(), Some("naïve plan 42"), "{name}");
        }
    }

    #[test]
    fn a_wrong_key_opens_nothing() {
        for (name, method, key, value) in VECTORS {
            let wrong = match (*method, key.len()) {
                ("pgp", n) if n > 100 => continue,
                ("pgp", _) => "wrong".to_owned(),
                _ => hex::encode([7u8; 32]),
            };
            assert_ne!(open(method, &wrong, value).as_deref(), Some("naïve plan 42"), "{name}");
        }
        assert!(open("aes-gcm", &hex::encode([7u8; 32]), "plain words").is_none());
    }

    #[test]
    fn a_mistyped_key_is_not_repeated() {
        let error = format!("{:#}", split("ssn=aes-gcm:c2VjcmV0").unwrap_err());
        assert!(!error.contains("c2VjcmV0"), "{error}");
        assert!(split("ssn=rot13").is_err());
    }
}
