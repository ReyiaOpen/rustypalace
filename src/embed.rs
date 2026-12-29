//! Turns text into vectors.

use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokenizers::Tokenizer;
use tokio::io::AsyncWriteExt;
use tract_onnx::prelude::*;

use crate::config::{EmbedderKind, Settings};
use crate::text::{sha256_hex, tokenize};

const HASH_DIMENSION: usize = 384;
/// Names recorded with each collection.
pub const MINILM_NAME: &str = "all-MiniLM-L6-v2";
pub const GEMMA_NAME: &str = "embeddinggemma_300m";
pub const HASH_NAME: &str = "rustypalace-hash";

const MINILM_URL: &str = "https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz";
const MINILM_SHA256: &str = "913d7300ceae3b2dbc2c50d1de4baacab4be7b9380491c27fab7418616a16ec3";
const MINILM_TOKENS: usize = 256;

/// The files Python MemPalace uses, at the same revision. The first holds the graph and names the
/// second, so both keep their names.
const GEMMA_URL: &str = "https://huggingface.co/onnx-community/embeddinggemma-300m-ONNX/resolve/\
                         5090578d9565bb06545b4552f76e6bc2c93e4a66";
const GEMMA_FILES: [(&str, &str); 3] = [
    ("tokenizer.json", "4dda02faaf32bc91031dc8c88457ac272b00c1016cc679757d1c441b248b9c47"),
    (
        "onnx/model_quantized.onnx_data",
        "705626e28e4c23c82ade34566b4197d97f534c12275fa406dfb71e9937d388c0",
    ),
    (
        "onnx/model_quantized.onnx",
        "172efde319fe1542dc41f31be6154910b05b78f7a861c265c4600eec906bd6d8",
    ),
];
const GEMMA_TOKENS: usize = 2048;
/// Python MemPalace puts this before stored text and queries alike, and keeps the first 384 of
/// the 768 numbers. Doing the same lets both programs use one palace.
const GEMMA_PREFIX: &str = "task: sentence similarity | query: ";
const GEMMA_DIMENSION: usize = 384;

type Model = Arc<TypedRunnableModel>;

/// A model that runs in this process.
pub struct Local {
    kind: EmbedderKind,
    model: Model,
    tokenizer: Tokenizer,
}

pub enum Embedder {
    Local(Box<Local>),
    Http { client: reqwest::Client, url: String, model: String, key: Option<String> },
    Hash,
}

fn present(dir: &Path, files: &[&str]) -> bool {
    files.iter().all(|f| dir.join(f).is_file())
}

/// Downloads the model once, checks its hash, and moves it into place whole.
async fn fetch_minilm(dir: &Path) -> Result<()> {
    if present(dir, &["model.onnx", "tokenizer.json"]) {
        return Ok(());
    }
    tracing::info!("downloading the all-MiniLM-L6-v2 model (about 80 MB)");
    let response = reqwest::get(MINILM_URL).await?.error_for_status()?;
    let bytes = response.bytes().await.context("the model download was cut off")?;
    let digest = hex::encode(Sha256::digest(&bytes));
    ensure!(digest == MINILM_SHA256, "the downloaded model has an unexpected hash: {digest}");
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

/// Downloads each missing file, and keeps it only if its hash is the expected one.
async fn fetch_gemma(dir: &Path) -> Result<()> {
    for (path, expected) in GEMMA_FILES {
        let name = path.rsplit('/').next().unwrap_or(path);
        if dir.join(name).is_file() {
            continue;
        }
        tracing::info!("downloading {name} of EmbeddingGemma (about 330 MB in all)");
        tokio::fs::create_dir_all(dir).await?;
        let partial = dir.join(format!("{name}.{}.part", std::process::id()));
        let fetched = async {
            let mut response =
                reqwest::get(format!("{GEMMA_URL}/{path}")).await?.error_for_status()?;
            let mut file = tokio::fs::File::create(&partial).await?;
            let mut hash = Sha256::new();
            while let Some(part) = response.chunk().await.context("the download was cut off")? {
                hash.update(&part);
                file.write_all(&part).await?;
            }
            file.sync_all().await?;
            let digest = hex::encode(hash.finalize());
            ensure!(digest == expected, "{name} has an unexpected hash: {digest}");
            tokio::fs::rename(&partial, dir.join(name)).await?;
            anyhow::Ok(())
        };
        let fetched = fetched.await;
        if fetched.is_err() {
            let _ = tokio::fs::remove_file(&partial).await;
        }
        fetched?;
    }
    Ok(())
}

/// Reads EmbeddingGemma's graph and fills in what this engine needs to be told.
fn read_gemma(dir: &Path) -> Result<InferenceModel> {
    let onnx = tract_onnx::onnx().with_ignore_output_shapes(true).with_ignore_value_info(true);
    let mut proto = onnx.proto_model_for_path(dir.join("model_quantized.onnx"))?;
    let nodes = &mut proto.graph.as_mut().context("the model file has no graph")?.node;
    // The file leaves the number of heads out. The model has three for queries, and one that the
    // keys share.
    for node in nodes.iter_mut().filter(|n| n.op_type == "RotaryEmbedding") {
        let heads = if node.name.contains("k_rotary") { 1 } else { 3 };
        node.attribute.iter_mut().filter(|a| a.name == "num_heads").for_each(|a| a.i = heads);
    }
    // The file expands its whole table of tokens and then picks a few rows, which takes 768 MB.
    // Picking the rows first gives the same numbers.
    let table = "model.embed_tokens.weight_quantized";
    let expand = nodes
        .iter()
        .position(|n| {
            n.op_type == "DequantizeLinear" && n.input.first().is_some_and(|i| i == table)
        })
        .context("the model file has no token table")?;
    let output = nodes[expand].output.first().cloned();
    let pick = nodes
        .iter()
        .position(|n| n.op_type == "Gather" && n.input.first() == output.as_ref())
        .context("the model file does not use its token table")?;
    let (mut expanded, mut picked) = (nodes[expand].clone(), nodes[pick].clone());
    expanded.output = std::mem::replace(&mut picked.output, vec!["rustypalace_rows".into()]);
    expanded.input[0] = "rustypalace_rows".into();
    picked.input[0] = table.into();
    (nodes[expand], nodes[pick]) = (picked, expanded);
    let folder = dir.to_str().context("the model folder's name is not valid text")?;
    let parsed = onnx.parse(&proto, Some(folder))?;
    ensure!(parsed.unresolved_inputs.is_empty(), "the model file is incomplete");
    let mut graph = parsed.model;
    graph.select_outputs_by_name(["sentence_embedding"])?;
    Ok(graph)
}

impl Local {
    fn load(kind: EmbedderKind, dir: &Path) -> Result<Self> {
        let (mut graph, max_length) = match kind {
            EmbedderKind::Gemma => (read_gemma(dir)?, GEMMA_TOKENS),
            _ => (tract_onnx::onnx().model_for_path(dir.join("model.onnx"))?, MINILM_TOKENS),
        };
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
        let truncation = tokenizers::TruncationParams { max_length, ..Default::default() };
        tokenizer.with_truncation(Some(truncation)).map_err(|e| anyhow::anyhow!("{e}"))?;
        Ok(Self { kind, model, tokenizer })
    }

    fn embed(&self, text: &str) -> Result<Vec<f32>> {
        let gemma = self.kind == EmbedderKind::Gemma;
        let prefixed = if gemma { format!("{GEMMA_PREFIX}{text}") } else { text.to_owned() };
        let tokens = self.tokenizer.encode(prefixed, true).map_err(|e| anyhow::anyhow!("{e}"))?;
        let tensor = |ids: &[u32]| -> Result<TValue> {
            let ids: Vec<i64> = ids.iter().map(|i| i64::from(*i)).collect();
            Ok(Tensor::from_shape(&[1, ids.len()], &ids)?.into_tvalue())
        };
        let mask = tensor(tokens.get_attention_mask())?;
        if gemma {
            // The tokenizer knows marks for images that this model has no numbers for.
            let known = self.tokenizer.get_vocab_size(false) as u32;
            let unknown = self.tokenizer.token_to_id("<unk>").context("no token for unknowns")?;
            let ids = tokens.get_ids().iter().map(|i| if *i < known { *i } else { unknown });
            let output = self.model.run(tvec!(tensor(&ids.collect::<Vec<_>>())?, mask))?;
            let output = output[0].clone().into_tensor().cast_to::<f32>()?.into_owned();
            let values = unsafe { output.as_slice_unchecked::<f32>() };
            ensure!(values.len() >= GEMMA_DIMENSION, "the model returned too few numbers");
            let vector = &values[..GEMMA_DIMENSION];
            ensure!(vector.iter().all(|x| x.is_finite()), "the model returned invalid numbers");
            return Ok(normalize(vector.to_vec()));
        }
        // The average of the token vectors.
        let (ids, types) = (tensor(tokens.get_ids())?, tensor(tokens.get_type_ids())?);
        let output = self.model.run(tvec!(ids, mask, types))?;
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
}

fn normalize(mut v: Vec<f32>) -> Vec<f32> {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        v.iter_mut().for_each(|x| *x /= norm);
    }
    v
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
        let kind = s.embedder.unwrap_or(EmbedderKind::Minilm);
        Ok(match kind {
            EmbedderKind::Hash => Self::Hash,
            EmbedderKind::Minilm | EmbedderKind::Gemma => {
                let dir = s.model_dir(kind);
                match kind {
                    EmbedderKind::Gemma => fetch_gemma(&dir).await,
                    _ => fetch_minilm(&dir).await,
                }
                .with_context(|| format!("cannot get the embedding model for {}", dir.display()))?;
                let load = tokio::task::spawn_blocking(move || Local::load(kind, &dir));
                Self::Local(Box::new(load.await??))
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
            Self::Local(local) if local.kind == EmbedderKind::Gemma => GEMMA_NAME,
            Self::Local(_) => MINILM_NAME,
            Self::Http { model, .. } => model,
            Self::Hash => HASH_NAME,
        }
    }

    pub async fn embed(self: &Arc<Self>, texts: Vec<String>) -> Result<Vec<Vec<f32>>> {
        match &**self {
            Self::Hash => Ok(texts.iter().map(|t| hashed(t)).collect()),
            Self::Local(_) => {
                let workers = std::thread::available_parallelism().map_or(1, |n| n.get());
                let size = texts.len().div_ceil(workers).max(1);
                let jobs: Vec<_> = texts
                    .chunks(size)
                    .map(|part| {
                        let (this, part) = (Arc::clone(self), part.to_vec());
                        tokio::task::spawn_blocking(move || {
                            let Self::Local(local) = &*this else { unreachable!() };
                            part.iter().map(|t| local.embed(t)).collect::<Result<_>>()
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
