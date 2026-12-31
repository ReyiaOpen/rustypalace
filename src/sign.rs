//! Signatures by which machines that sync know who wrote an event, whoever passed it on.
//!
//! A machine signs its own events when it hands them to a peer. The signature travels in the
//! metadata, which Python MemPalace keeps and passes on as it is. `peers.json` lists the public
//! keys of the machines whose events must be signed.

use std::collections::HashMap;

use anyhow::{Context, Result, ensure};
use aws_lc_rs::signature::{ED25519, Ed25519KeyPair, KeyPair, UnparsedPublicKey};
use base64::Engine;
use base64::engine::general_purpose::STANDARD_NO_PAD as BASE64;
use serde_json::{Map, Value, json};

use crate::logstream::event_places;
use crate::palace::Palace;
use crate::seal::{canonical, find_or_make};

/// Where the metadata of an event holds its signature.
const FIELD: &str = "_signature";
const SETTING: &str = "sync_key";

/// The public keys of other machines, by the name of their replica.
pub type Keys = HashMap<String, Vec<u8>>;

/// Reads keys as `public` writes them.
pub fn parse_keys(list: &Value) -> Result<Keys> {
    let one = |text: &Value| {
        let text = text.as_str().unwrap_or_default().trim();
        let parts =
            text.split_once(':').and_then(|(name, key)| Some((name, BASE64.decode(key).ok()?)));
        let (name, key) =
            parts.filter(|(name, key)| !name.is_empty() && key.len() == 32).with_context(|| {
                format!("{text:?} is not a key. Run `rustypalace sync-key` on the other machine")
            })?;
        Ok((name.to_owned(), key))
    };
    match list {
        Value::Null => Ok(Keys::new()),
        list => list.as_array().context("keys is not a list")?.iter().map(one).collect(),
    }
}

/// Everything in an event that its machine vouches for. Its artifacts count by their hashes.
fn message(event: &Value, artifacts: &Value) -> Vec<u8> {
    let mut meta = event["metadata"].as_object().cloned().unwrap_or_default();
    meta.remove(FIELD);
    let [fields, _] = event_places(event);
    let all = json!([fields, event["body"], canonical(&Value::Object(meta)), canonical(artifacts)]);
    format!("rustypalace event 1\0{all}").into_bytes()
}

fn challenge(replica: &str, nonce: &str) -> Vec<u8> {
    format!("rustypalace peer 1\0{replica}\0{nonce}").into_bytes()
}

fn is_signed(key: &[u8], message: &[u8], signature: &Value) -> bool {
    let signature = signature.as_str().and_then(|s| BASE64.decode(s).ok());
    signature.is_some_and(|s| UnparsedPublicKey::new(&ED25519, key).verify(message, &s).is_ok())
}

/// The hashes that an event names for its artifacts, if the machine with this key signed it.
pub fn verify(key: &[u8], event: &Value) -> Result<Map<String, Value>> {
    let signature = &event["metadata"][FIELD];
    ensure!(
        is_signed(key, &message(event, &signature["artifacts"]), &signature["by"]),
        "it is not signed by the machine that it names"
    );
    Ok(signature["artifacts"].as_object().cloned().unwrap_or_default())
}

/// Whether a peer has the key of the replica that it says it is.
pub fn is_proven(key: &[u8], replica: &str, nonce: &str, proof: &Value) -> bool {
    is_signed(key, &challenge(replica, nonce), proof)
}

/// Takes the signature off an event that is shown to somebody.
pub fn strip(event: &mut Value) {
    if let Some(meta) = event["metadata"].as_object_mut() {
        meta.remove(FIELD);
    }
}

/// The key of this palace. Everyone who uses one database is the same replica, so it is kept
/// there. A palace in files has it beside the user's other keys.
pub struct Signer {
    key: Ed25519KeyPair,
    replica: String,
}

impl Signer {
    /// `None` when the palace has no key yet and `make` is off.
    pub async fn load(palace: &Palace, make: bool) -> Result<Option<Self>> {
        let store = &palace.store;
        let seed = if store.chroma.is_some() {
            find_or_make(&store.settings, &format!("{}.sync", store.palace_key), make)?
        } else {
            let mut saved = palace.setting(SETTING).await?;
            if saved.is_none() && make {
                let new = json!({"seed": hex::encode(rand::random::<[u8; 32]>())});
                palace.set_setting(SETTING, new).await?;
                // Another process may have done the same just now, and the last one wins.
                saved = palace.setting(SETTING).await?;
            }
            let decode = |v: Value| hex::decode(v["seed"].as_str().unwrap_or_default());
            saved.map(decode).transpose()?.map(|s| s.try_into()).transpose().ok().flatten()
        };
        let Some(seed): Option<[u8; 32]> = seed else { return Ok(None) };
        let key =
            Ed25519KeyPair::from_seed_unchecked(&seed).ok().context("the sync key is damaged")?;
        Ok(Some(Self { key, replica: palace.log().replica().await? }))
    }

    /// What other machines put in their `peers.json`.
    pub fn public(&self) -> String {
        format!("{}:{}", self.replica, BASE64.encode(self.key.public_key().as_ref()))
    }

    fn by(&self, message: &[u8]) -> Value {
        BASE64.encode(self.key.sign(message).as_ref()).into()
    }

    pub fn prove(&self, nonce: &str) -> Value {
        self.by(&challenge(&self.replica, nonce))
    }

    /// Signs an event that was written here. `artifacts` holds the hashes of what it refers to.
    pub fn sign(&self, event: &mut Value, artifacts: Map<String, Value>) {
        let artifacts = Value::Object(artifacts);
        let by = self.by(&message(event, &artifacts));
        event["metadata"][FIELD] = json!({"by": by, "artifacts": artifacts});
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_signature_covers_the_whole_event() {
        let signer = |seed: u8| Signer {
            key: Ed25519KeyPair::from_seed_unchecked(&[seed; 32]).unwrap(),
            replica: "rep_a".into(),
        };
        let (a, b) = (signer(1), signer(2));
        let key = |s: &Signer| parse_keys(&json!([s.public()])).unwrap().remove("rep_a").unwrap();
        let mut event = json!({
            "id": "e", "body": "hello", "origin_replica": "rep_a", "origin_seq": 1,
            "artifact_ids": ["x"], "metadata": {"b": 1.0, "a": {"d": 1, "c": null}},
        });
        assert!(verify(&key(&a), &event).is_err());
        a.sign(&mut event, Map::from_iter([("x".to_owned(), json!("hash"))]));
        assert_eq!(verify(&key(&a), &event).unwrap()["x"], "hash");
        assert!(verify(&key(&b), &event).is_err());
        // Another program may write the same numbers and keys in another way.
        let mut same = event.clone();
        same["metadata"]["b"] = json!(1);
        same["metadata"]["a"] = json!({"c": null, "d": 1});
        assert!(verify(&key(&a), &same).is_ok());
        for (field, value) in
            [("body", json!("bye")), ("origin_seq", json!(2)), ("topic", json!("t"))]
        {
            let mut other = event.clone();
            other[field] = value;
            assert!(verify(&key(&a), &other).is_err(), "{field}");
        }
        event["metadata"]["_signature"]["artifacts"]["x"] = "other".into();
        assert!(verify(&key(&a), &event).is_err());
        assert!(is_proven(&key(&a), "rep_a", "n", &a.prove("n")));
        assert!(!is_proven(&key(&a), "rep_a", "m", &a.prove("n")));
        assert!(parse_keys(&json!(["rep_a:short"])).is_err());
    }
}
