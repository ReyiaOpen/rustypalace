//! Turns text into vectors.

use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokenizers::Tokenizer;
use tract_onnx::prelude::*;

use crate::config::{EmbedderKind, Settings};
use crate::text::{sha256_hex, tokenize};

const MODEL_URL: &str = "https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz";
const MODEL_SHA256: &str = "913d7300ceae3b2dbc2c50d1de4baacab4be7b9380491c27fab7418616a16ec3";
const MAX_TOKENS: usize = 256;
const HASH_DIMENSION: usize = 384;

type Model = Arc<TypedRunnableModel>;

pub enum Embedder {
    MiniLm { model: Model, tokenizer: Box<Tokenizer> },
    Http { client: reqwest::Client, url: String, model: String, key: Option<String> },
    Hash,
}

/// Downloads the model once, checks its hash, and moves it into place whole.
async fn fetch_model(dir: &Path) -> Result<()> {
    if dir.join("model.onnx").is_file() && dir.join("tokenizer.json").is_file() {
        return Ok(());
    }
    tracing::info!("downloading the all-MiniLM-L6-v2 model (about 80 MB)");
    let response = reqwest::get(MODEL_URL).await?.error_for_status()?;
    let bytes = response.bytes().await.context("the model download was cut off")?;
    let digest = hex::encode(Sha256::digest(&bytes));
    ensure!(digest == MODEL_SHA256, "the downloaded model has an unexpected hash: {digest}");
    let dir = dir.to_owned();
    tokio::task::spawn_blocking(move || {
        std::fs::create_dir_all(&dir)?;
        let mut archive = tar::Archive::new(flate2::read::GzDecoder::new(bytes.as_ref()));
        for entry in archive.entries()? {
            let mut entry = entry?;
            let name = entry.path()?.file_name().map(|n| n.to_owned());
            let Some(name) = name.filter(|n| n == "model.onnx" || n == "tokenizer.json") else {
                continue;
            };
            let partial = dir.join(format!("{}.{}.part", name.display(), std::process::id()));
            std::io::copy(&mut entry, &mut std::fs::File::create(&partial)?)?;
            std::fs::rename(partial, dir.join(name))?;
        }
        anyhow::Ok(())
    })
    .await?
}

fn load_model(dir: &Path) -> Result<(Model, Tokenizer)> {
    let mut graph = tract_onnx::onnx().model_for_path(dir.join("model.onnx"))?;
    let length = graph.symbols.sym("S");
    let inputs = graph.input_outlets()?.len();
    for i in 0..inputs {
        let shape = tvec!(1.to_dim(), length.to_dim());
        graph.set_input_fact(i, InferenceFact::dt_shape(i64::datum_type(), shape))?;
    }
    let model = graph.into_optimized()?.into_runnable()?;
    let load = Tokenizer::from_file(dir.join("tokenizer.json"));
    let mut tokenizer = load.map_err(|e| anyhow::anyhow!("cannot load the tokenizer: {e}"))?;
    tokenizer.with_padding(None);
    let truncation = tokenizers::TruncationParams { max_length: MAX_TOKENS, ..Default::default() };
    tokenizer.with_truncation(Some(truncation)).map_err(|e| anyhow::anyhow!("{e}"))?;
    Ok((model, tokenizer))
}

fn normalize(mut v: Vec<f32>) -> Vec<f32> {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        v.iter_mut().for_each(|x| *x /= norm);
    }
    v
}

/// Runs the model on one text and averages the token vectors.
fn minilm(model: &Model, tokenizer: &Tokenizer, text: &str) -> Result<Vec<f32>> {
    let tokens = tokenizer.encode(text, true).map_err(|e| anyhow::anyhow!("{e}"))?;
    let tensor = |ids: &[u32]| -> Result<TValue> {
        let ids: Vec<i64> = ids.iter().map(|i| i64::from(*i)).collect();
        Ok(Tensor::from_shape(&[1, ids.len()], &ids)?.into_tvalue())
    };
    let ids = tensor(tokens.get_ids())?;
    let mask = tensor(tokens.get_attention_mask())?;
    let types = tensor(tokens.get_type_ids())?;
    let output = model.run(tvec!(ids, mask, types))?;
    let shape = output[0].shape().to_vec();
    ensure!(shape.len() == 3, "the model returned an unexpected shape {shape:?}");
    let output = output[0].clone().into_tensor().cast_to::<f32>()?.into_owned();
    let values = unsafe { output.as_slice_unchecked::<f32>() };
    let mut sum = vec![0f32; shape[2]];
    for token in values.chunks_exact(shape[2]) {
        sum.iter_mut().zip(token).for_each(|(s, v)| *s += v);
    }
    Ok(normalize(sum))
}

fn hashed(text: &str) -> Vec<f32> {
    let mut v = vec![0f32; HASH_DIMENSION];
    for token in tokenize(text) {
        let h = u64::from_str_radix(&sha256_hex(token.as_bytes())[..15], 16).unwrap_or(0);
        v[h as usize % HASH_DIMENSION] += if h & (1 << 40) == 0 { 1.0 } else { -1.0 };
    }
    normalize(v)
}

impl Embedder {
    pub async fn load(s: &Settings) -> Result<Self> {
        Ok(match s.embedder {
            EmbedderKind::Hash => Self::Hash,
            EmbedderKind::Minilm => {
                let dir = s.model_dir();
                fetch_model(&dir).await.with_context(|| {
                    format!("cannot get the embedding model for {}", dir.display())
                })?;
                let (model, tokenizer) =
                    tokio::task::spawn_blocking(move || load_model(&dir)).await??;
                Self::MiniLm { model, tokenizer: Box::new(tokenizer) }
            }
            EmbedderKind::Http => {
                let url = s.embed_url.as_deref().context("the http embedder needs --embed-url")?;
                let model = s.embed_model.clone();
                let timeout = std::time::Duration::from_secs(120);
                Self::Http {
                    client: reqwest::Client::builder().timeout(timeout).build()?,
                    url: format!("{}/embeddings", url.trim_end_matches('/')),
                    model: model.context("the http embedder needs --embed-model")?,
                    key: s.embed_key.clone(),
                }
            }
        })
    }

    /// Name recorded with the palace, so two models never mix in one table.
    pub fn name(&self) -> &str {
        match self {
            Self::MiniLm { .. } => "all-MiniLM-L6-v2",
            Self::Http { model, .. } => model,
            Self::Hash => "rustypalace-hash",
        }
    }

    pub async fn embed(self: &Arc<Self>, texts: Vec<String>) -> Result<Vec<Vec<f32>>> {
        match &**self {
            Self::Hash => Ok(texts.iter().map(|t| hashed(t)).collect()),
            Self::MiniLm { .. } => {
                let workers = std::thread::available_parallelism().map_or(1, |n| n.get());
                let size = texts.len().div_ceil(workers).max(1);
                let jobs: Vec<_> = texts
                    .chunks(size)
                    .map(|part| {
                        let (this, part) = (Arc::clone(self), part.to_vec());
                        tokio::task::spawn_blocking(move || {
                            let Self::MiniLm { model, tokenizer } = &*this else { unreachable!() };
                            part.iter().map(|t| minilm(model, tokenizer, t)).collect::<Result<_>>()
                        })
                    })
                    .collect();
                let mut out: Vec<Vec<f32>> = Vec::with_capacity(texts.len());
                for job in jobs {
                    let part: Vec<Vec<f32>> = job.await??;
                    out.extend(part);
                }
                Ok(out)
            }
            Self::Http { model, .. } => {
                let mut out = Vec::with_capacity(texts.len());
                for batch in texts.chunks(64) {
                    let body = self.post(&json!({"model": model, "input": batch})).await?;
                    out.extend(parse_response(&body, batch.len())?);
                }
                Ok(out)
            }
        }
    }

    /// One vector for a chat message that holds an image, audio or video.
    pub async fn embed_message(&self, messages: Value) -> Result<Vec<f32>> {
        let Self::Http { model, .. } = self else {
            bail!("media needs --embedder http with a model that embeds it");
        };
        let request = json!({"model": model, "messages": messages, "encoding_format": "float"});
        let vector = parse_response(&self.post(&request).await?, 1)?.remove(0);
        ensure!(vector.iter().all(|x| x.is_finite()), "the embedding holds invalid numbers");
        ensure!(vector.iter().any(|x| *x != 0.0), "the embedding is empty");
        Ok(normalize(vector))
    }

    async fn post(&self, body: &Value) -> Result<Value> {
        let Self::Http { client, url, key, .. } = self else { bail!("there is no server") };
        let mut request = client.post(url).json(body);
        if let Some(key) = key {
            request = request.bearer_auth(key);
        }
        let response = request.send().await.context("the embedding server is down")?;
        let status = response.status();
        if !status.is_success() {
            let why: String = response.text().await.unwrap_or_default().chars().take(300).collect();
            bail!("the embedding server answered {status}: {why}");
        }
        Ok(response.json().await?)
    }
}

fn parse_response(body: &Value, expected: usize) -> Result<Vec<Vec<f32>>> {
    let data = body["data"].as_array().context("the embedding server sent no data")?;
    ensure!(data.len() == expected, "asked for {expected} embeddings, got {}", data.len());
    let mut out = vec![Vec::new(); expected];
    for (i, item) in data.iter().enumerate() {
        // Servers may answer out of order; `index` says which input an embedding is for.
        let index = item["index"].as_u64().map_or(i, |n| n as usize);
        let numbers = item["embedding"].as_array().context("an embedding is missing")?;
        let vector: Vec<f32> =
            numbers.iter().filter_map(|n| n.as_f64()).map(|n| n as f32).collect();
        ensure!(vector.len() == numbers.len() && !vector.is_empty(), "an embedding is malformed");
        *out.get_mut(index).context("an embedding has a bad index")? = vector;
    }
    ensure!(out.iter().all(|v| !v.is_empty()), "the embedding server repeated an index");
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn responses_are_put_back_in_order() {
        let body = json!({"data": [
            {"index": 1, "embedding": [2.0]}, {"index": 0, "embedding": [1.0]}]});
        assert_eq!(parse_response(&body, 2).unwrap(), [[1.0], [2.0]]);
        assert!(parse_response(&body, 3).is_err());
    }
}
