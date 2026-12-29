//! Palaces that MemPalace keeps on a Qdrant or Milvus server. Both are read through their REST
//! interfaces.

use std::time::Duration;

use anyhow::{Context, Result, ensure};
use reqwest::{Method, StatusCode};
use serde_json::{Map, Value, json};

use super::{Out, Record};
use crate::text::sha256_hex;

/// Records in one answer. A vector as JSON takes several kilobytes.
const PAGE: usize = 256;

pub struct Server {
    client: reqwest::Client,
    url: String,
    key: Option<String>,
    /// What the names of the palace's collections start with.
    prefix: String,
    database: Option<String>,
}

/// A name in the form that a server accepts, as MemPalace writes it.
pub fn slug(value: &str, dash: bool, max: usize) -> String {
    let mut safe = String::new();
    for c in value.chars() {
        if c.is_ascii_alphanumeric() || c == '_' || dash && c == '-' {
            safe.push(c);
        } else if !safe.ends_with('\u{1}') {
            safe.push('\u{1}');
        }
    }
    let safe = safe.replace('\u{1}', "_");
    let safe = safe.trim_matches('_');
    if safe.len() <= max {
        return safe.to_owned();
    }
    format!("{}_{}", &safe[..max - 13], &sha256_hex(value.as_bytes())[..12])
}

fn vector(value: &Value) -> Option<Vec<f32>> {
    let list = value.as_array()?;
    list.iter().map(|v| v.as_f64().map(|v| v as f32)).collect()
}

impl Server {
    pub fn new(
        url: &str,
        key: Option<String>,
        prefix: &str,
        database: Option<&str>,
    ) -> Result<Self> {
        // A redirect would hand the key to another server.
        let client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(Duration::from_secs(120))
            .build()?;
        // MemPalace also takes addresses for gRPC. The same port answers HTTP.
        let url = match url.split_once("://") {
            Some(("tcp" | "grpc", rest)) => format!("http://{rest}"),
            _ => url.to_owned(),
        };
        Ok(Self {
            client,
            url: url.trim_end_matches('/').to_owned(),
            key,
            prefix: prefix.to_owned(),
            database: database.filter(|d| !d.is_empty()).map(str::to_owned),
        })
    }

    async fn send(&self, method: Method, path: &str, body: Option<Value>) -> Result<Option<Value>> {
        let mut request = self.client.request(method, format!("{}{path}", self.url));
        if let Some(key) = &self.key {
            // Milvus reads the first header, and Qdrant the second.
            request = request.bearer_auth(key).header("api-key", key);
        }
        if let Some(body) = body {
            request = request.json(&body);
        }
        let answer = request.send().await.with_context(|| format!("cannot reach {}", self.url))?;
        let status = answer.status();
        if status == StatusCode::NOT_FOUND {
            return Ok(None);
        }
        let text = answer.text().await?;
        let start: String = text.chars().take(300).collect();
        ensure!(status.is_success(), "{} answered {status}: {start}", self.url);
        let value = serde_json::from_str(&text);
        value.map(Some).with_context(|| format!("{} answered: {start}", self.url))
    }

    // ------------------------------------------------------------ qdrant

    fn qdrant_path(&self, collection: &str) -> String {
        format!("/collections/{}_{}", self.prefix, slug(collection, true, 64))
    }

    pub async fn qdrant_has(&self, collection: &str) -> Result<bool> {
        Ok(self.send(Method::GET, &self.qdrant_path(collection), None).await?.is_some())
    }

    pub async fn read_qdrant(&self, collection: &str, out: &mut Out) -> Result<()> {
        let path = format!("{}/points/scroll", self.qdrant_path(collection));
        let mut body = json!({"limit": PAGE, "with_payload": true, "with_vector": true});
        loop {
            let answer = self.send(Method::POST, &path, Some(body.clone())).await?;
            let mut page = answer.context("the collection is gone")?["result"].take();
            for point in page["points"].as_array_mut().into_iter().flatten() {
                let held = &mut point["payload"];
                let id = held["mempalace_id"].as_str().context("a point has no mempalace_id")?;
                let named = |v: &Value| v.get("").or(v.get("default")).and_then(vector);
                out.send(Record {
                    id: id.to_owned(),
                    document: held["document"].as_str().unwrap_or_default().to_owned(),
                    metadata: match held["metadata"].take() {
                        Value::Object(metadata) => metadata,
                        _ => Map::new(),
                    },
                    vector: vector(&point["vector"]).or_else(|| named(&point["vector"])),
                })
                .await?;
            }
            if page["next_page_offset"].is_null() {
                return Ok(());
            }
            body["offset"] = page["next_page_offset"].take();
        }
    }

    // ------------------------------------------------------------ milvus

    async fn milvus(&self, action: &str, collection: &str, mut body: Value) -> Result<Value> {
        body["collectionName"] = format!("{}_{}", self.prefix, slug(collection, false, 120)).into();
        if let Some(database) = &self.database {
            body["dbName"] = database.as_str().into();
        }
        let path = format!("/v2/vectordb/{action}");
        let answer = self.send(Method::POST, &path, Some(body)).await?;
        let mut answer = answer.with_context(|| format!("{} is not a Milvus server", self.url))?;
        ensure!(
            answer["code"] == 0,
            "Milvus answered {}: {}",
            answer["code"],
            answer["message"].as_str().unwrap_or_default()
        );
        Ok(answer["data"].take())
    }

    pub async fn milvus_has(&self, collection: &str) -> Result<bool> {
        Ok(self.milvus("collections/has", collection, json!({})).await?["has"] == true)
    }

    /// Milvus answers with at most 16,384 rows, and in no particular order. So this halves the
    /// range of ids until each part is small, and checks that no row of a part is missing.
    pub async fn read_milvus(&self, collection: &str, out: &mut Out) -> Result<()> {
        self.milvus("collections/load", collection, json!({})).await?;
        let query = |filter: &str, fields: &[&str], limit: Option<usize>| {
            let mut body = json!({
                "filter": filter, "outputFields": fields, "consistencyLevel": "Strong",
            });
            if let Some(limit) = limit {
                body["limit"] = limit.into();
            }
            self.milvus("entities/query", collection, body)
        };
        let mut ranges = vec![(String::new(), None::<String>)];
        while let Some((after, until)) = ranges.pop() {
            let mut filter = format!("id > {}", json!(after));
            if let Some(until) = &until {
                filter += &format!(" and id <= {}", json!(until));
            }
            let counted = query(&filter, &["count(*)"], None).await?;
            let count = &counted[0]["count(*)"];
            let count = count.as_u64().or_else(|| count.as_str()?.parse().ok());
            let count = count.context("Milvus did not count the rows")? as usize;
            if count == 0 {
                continue;
            }
            if count > PAGE {
                let some = query(&filter, &["id"], Some(2 * PAGE)).await?;
                let ids = some.as_array().into_iter().flatten().filter_map(|r| r["id"].as_str());
                let mut ids: Vec<&str> = ids.collect();
                ids.sort_unstable();
                ensure!(ids.len() > 1, "Milvus did not list the rows after {after:?}");
                // The middle one is never the last, so both parts get smaller.
                let middle = ids[(ids.len() - 1) / 2].to_owned();
                ranges.push((middle.clone(), until));
                ranges.push((after, Some(middle)));
                continue;
            }
            let fields = ["id", "document", "metadata", "vector"];
            let mut rows = query(&filter, &fields, Some(PAGE)).await?;
            let rows = rows.as_array_mut().map(std::mem::take).unwrap_or_default();
            ensure!(rows.len() == count, "Milvus sent {} of {count} rows", rows.len());
            for mut row in rows {
                out.send(Record {
                    id: row["id"].as_str().context("a row has no id")?.to_owned(),
                    document: row["document"].as_str().unwrap_or_default().to_owned(),
                    metadata: match row["metadata"].take() {
                        Value::Object(metadata) => metadata,
                        Value::String(text) => serde_json::from_str(&text)?,
                        _ => Map::new(),
                    },
                    vector: vector(&row["vector"]),
                })
                .await?;
            }
        }
        Ok(())
    }
}
