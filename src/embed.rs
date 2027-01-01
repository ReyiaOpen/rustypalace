//! Turns text into vectors.

use std::cmp::Reverse;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use prost::Message;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokenizers::Tokenizer;
use tokio::sync::oneshot;
use tract_onnx::pb::ModelProto;
use tract_onnx::prelude::*;

use crate::config::{Device, EmbedderKind, Settings};
use crate::engine::{self, Graph, Library};
use crate::mine::project;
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
        engine::download(&format!("{GEMMA_URL}/{path}"), expected, &dir.join(name)).await?;
    }
    Ok(())
}

/// EmbeddingGemma's graph, changed so that it picks the rows it needs from its table of tokens
/// and then expands them. The file does it the other way round, which takes 768 MB. The numbers
/// are the same.
fn gemma_graph(dir: &Path) -> Result<ModelProto> {
    let mut proto = tract_onnx::onnx().proto_model_for_path(dir.join("model_quantized.onnx"))?;
    let nodes = &mut proto.graph.as_mut().context("the model file has no graph")?.node;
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
    Ok(proto)
}

/// Prepares a model for the engine that is part of this program.
fn built_in(kind: EmbedderKind, dir: &Path) -> Result<Arc<TypedRunnableModel>> {
    let mut graph = if kind == EmbedderKind::Gemma {
        let mut proto = gemma_graph(dir)?;
        // The file leaves the number of heads out. The model has three for queries, and one that
        // the keys share.
        let nodes = proto.graph.iter_mut().flat_map(|g| &mut g.node);
        for node in nodes.filter(|n| n.op_type == "RotaryEmbedding") {
            let heads = if node.name.contains("k_rotary") { 1 } else { 3 };
            node.attribute.iter_mut().filter(|a| a.name == "num_heads").for_each(|a| a.i = heads);
        }
        let folder = dir.to_str().context("the model folder's name is not valid text")?;
        let onnx = tract_onnx::onnx().with_ignore_output_shapes(true).with_ignore_value_info(true);
        let parsed = onnx.parse(&proto, Some(folder))?;
        ensure!(parsed.unresolved_inputs.is_empty(), "the model file is incomplete");
        let mut graph = parsed.model;
        graph.select_outputs_by_name([kind_of(kind).output])?;
        graph
    } else {
        tract_onnx::onnx().model_for_path(dir.join("model.onnx"))?
    };
    let length = graph.symbols.sym("S");
    for i in 0..graph.input_outlets()?.len() {
        let shape = tvec!(1.to_dim(), length.to_dim());
        graph.set_input_fact(i, InferenceFact::dt_shape(i64::datum_type(), shape))?;
    }
    graph.into_optimized()?.into_runnable()
}

/// What sets one local model apart from the other.
struct Traits {
    prefix: &'static str,
    max_tokens: usize,
    inputs: &'static [&'static str],
    output: &'static str,
}

fn kind_of(kind: EmbedderKind) -> Traits {
    match kind {
        EmbedderKind::Gemma => Traits {
            prefix: GEMMA_PREFIX,
            max_tokens: GEMMA_TOKENS,
            inputs: &["input_ids", "attention_mask"],
            output: "sentence_embedding",
        },
        _ => Traits {
            prefix: "",
            max_tokens: MINILM_TOKENS,
            inputs: &["input_ids", "attention_mask", "token_type_ids"],
            output: "last_hidden_state",
        },
    }
}

enum Engine {
    /// The one that is part of this program.
    BuiltIn(Arc<TypedRunnableModel>),
    Onnx {
        model: Box<engine::Model>,
        gpu: bool,
        /// Loads the model again for the CPU, for texts that the GPU fails on.
        spare: Option<Spare>,
    },
}

struct Spare {
    dir: PathBuf,
    library: Library,
    model: OnceLock<Result<engine::Model, String>>,
}

fn on_onnx(kind: EmbedderKind, dir: &Path, library: &Library, gpu: bool) -> Result<engine::Model> {
    let graph = match kind {
        EmbedderKind::Gemma => Graph::Memory(gemma_graph(dir)?.encode_to_vec(), dir.to_owned()),
        _ => Graph::File(dir.join("model.onnx")),
    };
    let Traits { inputs, output, .. } = kind_of(kind);
    engine::Model::load(library, &graph, inputs, output, gpu)
}

/// Text that every engine must turn into the same vector, and those vectors: 384 numbers for
/// MiniLM, and then 384 for EmbeddingGemma.
const REFERENCE: &str = "The invoices table was split because one tenant filled it.";
const REFERENCE_VECTORS: &[u8] = include_bytes!("reference.bin");

fn reference(kind: EmbedderKind) -> Vec<f32> {
    let skip = if kind == EmbedderKind::Gemma { 384 } else { 0 };
    let numbers = REFERENCE_VECTORS.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b));
    numbers.skip(skip).take(384).collect()
}

pub(crate) fn similarity(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// One text on its way through the model.
struct Job {
    tokens: Vec<u32>,
    /// Whether somebody waits for it, so that it goes ahead of what is mined.
    first: bool,
    reply: oneshot::Sender<Result<Vec<f32>>>,
}

#[derive(Default)]
struct Queue {
    jobs: VecDeque<Job>,
    closed: bool,
}

/// A model that runs in this process. Its threads take texts from one queue, so files that are
/// mined side by side share batches and keep every core busy.
pub struct Local {
    kind: EmbedderKind,
    engine: Engine,
    tokenizer: Tokenizer,
    queue: Mutex<Queue>,
    more: Condvar,
    /// Why a GPU that seems to be here is not used.
    problem: Option<String>,
    /// Texts that were embedded, and those of them that the GPU failed on.
    done: AtomicUsize,
    spared: AtomicUsize,
}

impl Local {
    fn load(
        kind: EmbedderKind,
        dir: &Path,
        library: Option<&Library>,
        device: Device,
    ) -> Result<Arc<Self>> {
        let load = Tokenizer::from_file(dir.join("tokenizer.json"));
        let mut tokenizer = load.map_err(|e| anyhow::anyhow!("cannot load the tokenizer: {e}"))?;
        tokenizer.with_padding(None);
        let max_length = kind_of(kind).max_tokens;
        let truncation = tokenizers::TruncationParams { max_length, ..Default::default() };
        tokenizer.with_truncation(Some(truncation)).map_err(|e| anyhow::anyhow!("{e}"))?;
        let with = |engine, tokenizer| Self {
            kind,
            engine,
            tokenizer,
            queue: Mutex::default(),
            more: Condvar::new(),
            problem: None,
            done: AtomicUsize::new(0),
            spared: AtomicUsize::new(0),
        };
        let mut problem = None;
        if let Some(library) = library.filter(|l| l.cuda && device != Device::Cpu) {
            let on_gpu = || {
                let model = on_onnx(kind, dir, library, true)?;
                let spare = (device == Device::Auto).then(|| Spare {
                    dir: dir.to_owned(),
                    library: library.clone(),
                    model: OnceLock::new(),
                });
                let local =
                    with(Engine::Onnx { model: model.into(), gpu: true, spare }, tokenizer.clone());
                // A GPU that does not support the model fully can give wrong numbers.
                let vector = local.run_main(&[&local.tokens(REFERENCE)?])?.remove(0);
                let same = similarity(&vector, &reference(kind));
                ensure!(same > 0.999, "it makes other vectors than it should ({same:.4})");
                anyhow::Ok(local)
            };
            match on_gpu() {
                Ok(local) => return Ok(Arc::new(local)),
                Err(e) if device == Device::Cuda => {
                    bail!("cannot use the GPU: {}", engine::gpu_problem(&e));
                }
                Err(e) => problem = Some(engine::gpu_problem(&e)),
            }
        } else if device == Device::Auto && engine::has_driver() {
            let missing = "this machine has an NVIDIA driver, but this user has no ONNX Runtime for \
                        GPUs. Run: rustypalace engine install cuda, or cuda12 for older GPUs";
            problem = Some(missing.into());
        }
        if let Some(problem) = &problem {
            tracing::warn!("using the CPU: {problem}");
        }
        let engine = match library.map(|library| on_onnx(kind, dir, library, false)) {
            Some(Ok(model)) => Engine::Onnx { model: model.into(), gpu: false, spare: None },
            Some(Err(e)) => {
                tracing::warn!("ONNX Runtime is not used: {e:#}");
                Engine::BuiltIn(built_in(kind, dir)?)
            }
            None => Engine::BuiltIn(built_in(kind, dir)?),
        };
        Ok(Arc::new(Self { problem, ..with(engine, tokenizer) }))
    }

    fn on_gpu(&self) -> bool {
        matches!(self.engine, Engine::Onnx { gpu: true, .. })
    }

    fn tokens(&self, text: &str) -> Result<Vec<u32>> {
        let text = format!("{}{text}", kind_of(self.kind).prefix);
        let tokens = self.tokenizer.encode(text, true).map_err(|e| anyhow::anyhow!("{e}"))?;
        let mut ids = tokens.get_ids().to_vec();
        if self.kind == EmbedderKind::Gemma {
            // The tokenizer knows marks for images that this model has no numbers for.
            let known = self.tokenizer.get_vocab_size(false) as u32;
            let unknown = self.tokenizer.token_to_id("<unk>").context("no token for unknowns")?;
            ids.iter_mut().filter(|i| **i >= known).for_each(|i| *i = unknown);
        }
        Ok(ids)
    }

    /// The vectors of several texts.
    fn run(&self, texts: &[&[u32]]) -> Result<Vec<Vec<f32>>> {
        self.run_main(texts).or_else(|e| self.run_parts(texts, e))
    }

    /// What a GPU has no memory for is done in smaller parts, and at last on the CPU.
    fn run_parts(&self, texts: &[&[u32]], failed: anyhow::Error) -> Result<Vec<Vec<f32>>> {
        if texts.len() > 1 {
            let (first, second) = texts.split_at(texts.len() / 2);
            let mut vectors = self.run(first)?;
            vectors.extend(self.run(second)?);
            return Ok(vectors);
        }
        let Engine::Onnx { spare: Some(spare), .. } = &self.engine else { return Err(failed) };
        let model = spare.model.get_or_init(|| {
            tracing::warn!("the GPU failed, so the CPU does what it cannot: {failed:#}");
            on_onnx(self.kind, &spare.dir, &spare.library, false).map_err(|e| format!("{e:#}"))
        });
        match model {
            Ok(model) => {
                self.spared.fetch_add(1, Ordering::Relaxed);
                self.run_onnx(model, texts)
            }
            Err(e) => bail!("{e}"),
        }
    }

    fn run_main(&self, texts: &[&[u32]]) -> Result<Vec<Vec<f32>>> {
        let graph = match &self.engine {
            Engine::Onnx { model, .. } => return self.run_onnx(model, texts),
            Engine::BuiltIn(graph) => graph,
        };
        let mut out = Vec::with_capacity(texts.len());
        for text in texts {
            let inputs = self.inputs(&[text], text.len());
            let inputs = inputs.into_iter().map(|numbers| {
                Ok(Tensor::from_shape(&[1, numbers.len()], &numbers)?.into_tvalue())
            });
            let output = graph.run(inputs.collect::<TractResult<_>>()?)?;
            let shape = output[0].shape().to_vec();
            let output = output[0].clone().into_tensor().cast_to::<f32>()?.into_owned();
            // SAFETY: the tensor was just cast to this type.
            let values = unsafe { output.as_slice_unchecked::<f32>() };
            out.extend(self.vectors(&[text], &shape, values)?);
        }
        Ok(out)
    }

    fn run_onnx(&self, model: &engine::Model, texts: &[&[u32]]) -> Result<Vec<Vec<f32>>> {
        let length = texts.iter().map(|t| t.len()).max().unwrap_or(0);
        let (shape, values) = model.run(texts.len(), length, self.inputs(texts, length))?;
        self.vectors(texts, &shape, &values)
    }

    /// The tokens, a mask of which are real, and for MiniLM their types, which are all zero.
    fn inputs(&self, texts: &[&[u32]], length: usize) -> Vec<Vec<i64>> {
        let fill = |number: fn(&u32) -> i64| -> Vec<i64> {
            let padded = |t: &&[u32]| {
                let mut row: Vec<i64> = t.iter().map(number).collect();
                row.resize(length, 0);
                row
            };
            texts.iter().flat_map(padded).collect()
        };
        let all: [fn(&u32) -> i64; 3] = [|i| i64::from(*i), |_| 1, |_| 0];
        all.into_iter().take(kind_of(self.kind).inputs.len()).map(fill).collect()
    }

    /// Makes vectors of what the model returned.
    fn vectors(&self, texts: &[&[u32]], shape: &[usize], values: &[f32]) -> Result<Vec<Vec<f32>>> {
        let rows = texts.len();
        ensure!(
            shape.first() == Some(&rows) && shape.iter().product::<usize>() == values.len(),
            "the model returned an unexpected shape {shape:?}"
        );
        let mut out = Vec::with_capacity(rows);
        for (text, values) in texts.iter().zip(values.chunks_exact(values.len() / rows)) {
            let vector = if self.kind == EmbedderKind::Gemma {
                ensure!(values.len() >= GEMMA_DIMENSION, "the model returned too few numbers");
                values[..GEMMA_DIMENSION].to_vec()
            } else {
                // The average of the token vectors.
                ensure!(shape.len() == 3, "the model returned an unexpected shape {shape:?}");
                let mut sum = vec![0f32; shape[2]];
                for token in values.chunks_exact(shape[2]).take(text.len()) {
                    sum.iter_mut().zip(token).for_each(|(s, v)| *s += v);
                }
                sum
            };
            ensure!(vector.iter().all(|x| x.is_finite()), "the model returned invalid numbers");
            out.push(normalize(vector));
        }
        Ok(out)
    }

    /// The next texts to do at once, or `None` when the queue is closed and empty. `taken` holds what
    /// this thread took from the queue before, the longest first.
    fn next(&self, taken: &mut Vec<Job>, tokens: usize) -> Option<Vec<Job>> {
        // The CPU does texts one by one, because padding costs more than a batch saves.
        let most = if self.on_gpu() { 128 } else { 1 };
        let mut queue = self.queue.lock().unwrap();
        loop {
            // Somebody waits for these, and the ones that were taken are only mined.
            if queue.jobs.front().is_some_and(|job| job.first)
                && let Some(job) = queue.jobs.pop_front()
            {
                return Some(vec![job]);
            }
            if taken.is_empty() {
                let n = queue.jobs.len().min(most);
                taken.extend(queue.jobs.drain(..n));
                // Texts of similar length need little padding.
                taken.sort_by_key(|job| Reverse(job.tokens.len()));
            }
            // Nobody waits for the closed ones any more.
            taken.retain(|job| !job.reply.is_closed());
            let mut batch = Vec::new();
            while let Some(job) = taken
                .pop_if(|job| batch.is_empty() || (batch.len() + 1) * job.tokens.len() <= tokens)
            {
                batch.push(job);
            }
            if !batch.is_empty() {
                return Some(batch);
            }
            if queue.jobs.is_empty() {
                if queue.closed {
                    return None;
                }
                queue = self.more.wait(queue).unwrap();
            }
        }
    }

    /// Does what is in the queue until it is closed.
    fn work(&self) {
        let (mut taken, mut load) = (Vec::new(), Load::default());
        while let Some(batch) = self.next(&mut taken, load.tokens) {
            let texts: Vec<&[u32]> = batch.iter().map(|job| job.tokens.as_slice()).collect();
            let (started, mut whole) = (Instant::now(), true);
            let run = std::panic::AssertUnwindSafe(|| {
                self.run_main(&texts).or_else(|e| {
                    whole = false;
                    self.run_parts(&texts, e)
                })
            });
            let done = std::panic::catch_unwind(run)
                .unwrap_or_else(|_| Err(anyhow::anyhow!("the model stopped working")));
            if self.on_gpu() {
                let used = texts.len() * texts.iter().map(|t| t.len()).max().unwrap_or(0);
                load.adapt(used, started.elapsed(), whole || texts.len() == 1);
            }
            match done {
                Ok(vectors) => {
                    self.done.fetch_add(batch.len(), Ordering::Relaxed);
                    for (job, vector) in batch.into_iter().zip(vectors) {
                        let _ = job.reply.send(Ok(vector));
                    }
                }
                Err(e) => {
                    let why = format!("{e:#}");
                    for job in batch {
                        let _ = job.reply.send(Err(anyhow::anyhow!("{why}")));
                    }
                }
            }
        }
    }
}

/// How many tokens a GPU gets in one batch, with padding. GPUs differ a hundredfold in speed, and a
/// search waits for the batch that runs. So a batch grows and shrinks with the time it takes, and
/// stays below what the GPU had no memory for.
struct Load {
    tokens: usize,
    most: usize,
}

impl Default for Load {
    fn default() -> Self {
        Self { tokens: 4096, most: 16_384 }
    }
}

impl Load {
    /// One text of the greatest length.
    const LEAST: usize = GEMMA_TOKENS;
    const SLOW: Duration = Duration::from_millis(300);

    fn adapt(&mut self, used: usize, took: Duration, whole: bool) {
        if !whole {
            self.most = (used / 2).clamp(Self::LEAST, self.most);
            self.tokens = self.tokens.min(self.most);
        } else if took > Self::SLOW {
            self.tokens = (self.tokens / 2).max(Self::LEAST);
        } else if took < Self::SLOW / 3 && used > self.tokens / 2 {
            self.tokens = (self.tokens * 2).min(self.most);
        }
    }
}

/// A loaded model and its threads, which stop when this is dropped.
pub struct Running(Arc<Local>);

impl Running {
    fn start(local: Arc<Local>) -> Self {
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        for _ in 0..if local.on_gpu() { 1 } else { cores } {
            let local = local.clone();
            std::thread::spawn(move || local.work());
        }
        Self(local)
    }

    async fn embed(&self, texts: Vec<String>, first: bool) -> Result<Vec<Vec<f32>>> {
        let local = self.0.clone();
        let cut = move || texts.iter().map(|t| local.tokens(t)).collect::<Result<Vec<_>>>();
        let texts = tokio::task::spawn_blocking(cut).await??;
        let mut replies = Vec::with_capacity(texts.len());
        {
            let mut queue = self.0.queue.lock().unwrap();
            for tokens in texts {
                let (reply, receiver) = oneshot::channel();
                replies.push(receiver);
                let job = Job { tokens, first, reply };
                if first {
                    queue.jobs.push_front(job);
                } else {
                    queue.jobs.push_back(job);
                }
            }
        }
        self.0.more.notify_all();
        let mut out = Vec::with_capacity(replies.len());
        for reply in replies {
            out.push(reply.await.context("the embedding model stopped")??);
        }
        Ok(out)
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        self.0.queue.lock().unwrap().closed = true;
        self.0.more.notify_all();
    }
}

pub enum Embedder {
    Local(Running),
    Http { client: reqwest::Client, url: String, model: String, key: Option<String> },
    Hash,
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

/// The folder with a local model's files, which are downloaded if they are missing.
async fn files(s: &Settings, kind: EmbedderKind) -> Result<PathBuf> {
    let dir = s.model_dir(kind);
    match kind {
        EmbedderKind::Gemma => fetch_gemma(&dir).await,
        _ => fetch_minilm(&dir).await,
    }
    .with_context(|| format!("cannot get the embedding model for {}", dir.display()))?;
    Ok(dir)
}

/// Runs a local model on the CPU, and on the GPU if there is one, and reports how fast each is and
/// whether both make the vectors they should. Needs no palace.
pub async fn check(s: &Settings) -> Result<Value> {
    let kind = s.embedder.unwrap_or(EmbedderKind::Gemma);
    ensure!(
        matches!(kind, EmbedderKind::Gemma | EmbedderKind::Minilm),
        "only gemma and minilm run in this program"
    );
    let dir = files(s, kind).await?;
    let library = engine::find(s)?;
    let pieces = project::chunk(include_str!("../README.md"), 800, 100, 50);
    let texts: Vec<String> = pieces.into_iter().take(40).map(|p| p.text).collect();
    let mut out = json!({
        "model": Settings { embedder: Some(kind), ..s.clone() }.embedder_name(),
        "library": library.as_ref().map(|l| l.path.display().to_string()),
    });
    let mut success = true;
    let mut on_cpu: Vec<Vec<f32>> = Vec::new();
    for device in [Device::Cpu, Device::Cuda] {
        if device == Device::Cuda && !library.as_ref().is_some_and(|l| l.cuda) {
            out["gpu"] = "not tried. Run: rustypalace engine install cuda".into();
            success &= s.device != Device::Cuda;
            continue;
        }
        let (dir, library) = (dir.clone(), library.clone());
        let started = Instant::now();
        let load = move || Local::load(kind, &dir, library.as_ref(), device);
        let local = match tokio::task::spawn_blocking(load).await? {
            Ok(local) => local,
            Err(e) => {
                out["gpu"] = json!({"works": false, "problem": format!("{e:#}")});
                success = false;
                continue;
            }
        };
        let loaded = started.elapsed().as_secs_f64();
        let embedder = Embedder::Local(Running::start(local));
        let same = similarity(&embedder.embed_first(REFERENCE.into()).await?, &reference(kind));
        // The first run on a GPU also prepares it, so it does not count.
        embedder.embed(texts.clone()).await?;
        let rounds = if device == Device::Cuda { 10 } else { 1 };
        let many = std::iter::repeat_n(&texts, rounds).flatten().cloned().collect::<Vec<_>>();
        let (count, started) = (many.len(), Instant::now());
        let vectors = embedder.embed(many).await?;
        let took = started.elapsed().as_secs_f64();
        let started = Instant::now();
        embedder.embed_first("What did we decide about the login page?".into()).await?;
        let query = started.elapsed().as_secs_f64();
        let mut report = json!({
            "engine": embedder.engine(), "works": same > 0.999,
            "similarity_to_reference": round(f64::from(same), 5),
            "seconds_to_load": round(loaded, 1),
            "drawers_a_second": round(count as f64 / took, 1),
            "milliseconds_for_a_query": round(query * 1000.0, 1),
        });
        if device == Device::Cpu {
            on_cpu = vectors;
        } else {
            let pairs = vectors.iter().zip(on_cpu.iter().cycle());
            let worst = pairs.map(|(a, b)| similarity(a, b)).fold(1.0, f32::min);
            report["lowest_similarity_to_cpu"] = round(f64::from(worst), 5).into();
            report["works"] = (same > 0.999 && worst > 0.999).into();
        }
        success &= report["works"] == true;
        out[if device == Device::Cpu { "cpu" } else { "gpu" }] = report;
    }
    out["success"] = success.into();
    Ok(out)
}

fn round(n: f64, places: i32) -> f64 {
    let by = 10f64.powi(places);
    (n * by).round() / by
}

impl Embedder {
    pub async fn load(s: &Settings) -> Result<Self> {
        let kind = s.embedder.unwrap_or(EmbedderKind::Minilm);
        Ok(match kind {
            EmbedderKind::Hash => Self::Hash,
            EmbedderKind::Minilm | EmbedderKind::Gemma => {
                let dir = files(s, kind).await?;
                let (library, device) = (engine::find(s)?, s.device);
                ensure!(
                    device != Device::Cuda || library.as_ref().is_some_and(|l| l.cuda),
                    "there is no ONNX Runtime for GPUs here. Run: rustypalace engine install cuda"
                );
                if library.is_none() && kind == EmbedderKind::Gemma {
                    tracing::info!("`rustypalace engine install` makes EmbeddingGemma faster");
                }
                let load = move || Local::load(kind, &dir, library.as_ref(), device);
                let local = Self::Local(Running::start(tokio::task::spawn_blocking(load).await??));
                tracing::info!("{} runs in {}", local.name(), local.engine());
                local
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
            Self::Local(running) if running.0.kind == EmbedderKind::Gemma => GEMMA_NAME,
            Self::Local(_) => MINILM_NAME,
            Self::Http { model, .. } => model,
            Self::Hash => HASH_NAME,
        }
    }

    /// What runs a local model, in words.
    pub fn engine(&self) -> &'static str {
        match self {
            Self::Local(running) => match &running.0.engine {
                Engine::BuiltIn(_) => "the built-in engine on the CPU",
                Engine::Onnx { gpu: false, .. } => "ONNX Runtime on the CPU",
                Engine::Onnx { gpu: true, .. } => "ONNX Runtime on the GPU, with CUDA",
            },
            Self::Http { .. } => "a server",
            Self::Hash => "none",
        }
    }

    pub fn on_gpu(&self) -> bool {
        matches!(self, Self::Local(running) if running.0.on_gpu())
    }

    /// What makes the vectors, for people who want to know whether the GPU is in use.
    pub fn describe(&self) -> Value {
        let mut out = json!({"model": self.name(), "engine": self.engine()});
        if let Self::Local(Running(local)) = self {
            out["texts"] = local.done.load(Ordering::Relaxed).into();
            if local.on_gpu() {
                out["texts_gpu_failed_on"] = local.spared.load(Ordering::Relaxed).into();
            }
            if let Some(problem) = &local.problem {
                out["gpu_problem"] = problem.as_str().into();
            }
        }
        out
    }

    pub async fn embed(&self, texts: Vec<String>) -> Result<Vec<Vec<f32>>> {
        self.embed_in_turn(texts, false).await
    }

    /// Embeds what somebody waits for ahead of what is being mined.
    pub async fn embed_first(&self, text: String) -> Result<Vec<f32>> {
        let vector = self.embed_in_turn(vec![text], true).await?.pop();
        vector.context("the embedder returned nothing")
    }

    async fn embed_in_turn(&self, texts: Vec<String>, first: bool) -> Result<Vec<Vec<f32>>> {
        match self {
            Self::Hash => Ok(texts.iter().map(|t| hashed(t)).collect()),
            Self::Local(running) => running.embed(texts, first).await,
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
    fn reference_vectors_are_whole() {
        for kind in [EmbedderKind::Minilm, EmbedderKind::Gemma] {
            let vector = reference(kind);
            assert_eq!(vector.len(), 384);
            assert!((similarity(&vector, &vector) - 1.0).abs() < 1e-5);
        }
        assert!(
            similarity(&reference(EmbedderKind::Minilm), &reference(EmbedderKind::Gemma)) < 0.5
        );
    }

    #[test]
    fn batches_fit_the_gpu() {
        let (fast, slow) = (Duration::from_millis(20), Duration::from_secs(1));
        let mut load = Load::default();
        // Small batches say nothing about large ones.
        load.adapt(100, fast, true);
        assert_eq!(load.tokens, 4096);
        for _ in 0..5 {
            load.adapt(load.tokens, fast, true);
        }
        assert_eq!(load.tokens, 16_384);
        // It has no memory for that many, so it does not get them again.
        load.adapt(16_000, slow, false);
        assert_eq!(load.tokens, 8000);
        load.adapt(8000, fast, true);
        assert_eq!(load.tokens, 8000);
        for _ in 0..5 {
            load.adapt(load.tokens, slow, true);
        }
        assert_eq!(load.tokens, Load::LEAST);
    }

    #[test]
    fn responses_are_put_back_in_order() {
        let body = json!({"data": [
            {"index": 1, "embedding": [2.0]}, {"index": 0, "embedding": [1.0]}]});
        assert_eq!(parse_response(&body, 2).unwrap(), [[1.0], [2.0]]);
        assert!(parse_response(&body, 3).is_err());
    }

    /// Needs the MiniLM model and ONNX Runtime, which `rustypalace engine install` and
    /// `rustypalace --embedder minilm engine check` download.
    #[tokio::test]
    #[ignore = "needs a model and ONNX Runtime"]
    async fn batches_and_fallbacks_make_the_same_vectors() {
        #[derive(clap::Parser)]
        struct Cli {
            #[command(flatten)]
            settings: Settings,
        }
        let settings = <Cli as clap::Parser>::parse_from(["test"]).settings;
        let kind = EmbedderKind::Minilm;
        let dir = settings.model_dir(kind);
        let library = engine::find(&settings).unwrap().unwrap();
        let mut local = Local::load(kind, &dir, Some(&library), Device::Cpu).unwrap();
        let texts = ["One.", REFERENCE, "A longer text that says something else entirely, twice."];
        let tokens: Vec<_> = texts.iter().map(|t| local.tokens(t).unwrap()).collect();
        let tokens: Vec<&[u32]> = tokens.iter().map(Vec::as_slice).collect();
        let alone: Vec<_> = tokens.iter().map(|t| local.run(&[t]).unwrap().remove(0)).collect();
        let same = |vectors: Vec<Vec<f32>>| {
            assert_eq!(vectors.len(), alone.len());
            assert!(vectors.iter().zip(&alone).all(|(a, b)| similarity(a, b) > 0.99999));
        };
        same(local.run(&tokens).unwrap());
        assert!(local.spared.load(Ordering::Relaxed) == 0);
        assert!(similarity(&alone[1], &reference(kind)) > 0.99999);

        // A search goes ahead of what is mined, also of what was taken from the queue already.
        let job = |length: usize, first| {
            let (reply, receiver) = oneshot::channel();
            (Job { tokens: vec![1; length], first, reply }, receiver)
        };
        let (jobs, _receivers): (Vec<_>, Vec<_>) =
            [30, 10, 20].map(|n| job(n, false)).into_iter().unzip();
        let (search, _receiver) = job(5, true);
        let Engine::Onnx { gpu, .. } = &mut Arc::get_mut(&mut local).unwrap().engine else {
            panic!("ONNX Runtime is not used");
        };
        *gpu = true;
        local.queue.lock().unwrap().jobs.extend(jobs);
        let (mut taken, mut lengths) = (Vec::new(), Vec::new());
        let mut next = || {
            let batch = local.next(&mut taken, 40).unwrap();
            lengths.push(batch.iter().map(|job| job.tokens.len()).collect::<Vec<_>>());
        };
        next();
        local.queue.lock().unwrap().jobs.push_front(search);
        next();
        next();
        assert_eq!(lengths, [vec![10, 20], vec![5], vec![30]]);

        // Stands in for a GPU that runs out of memory: every run fails.
        let graph = Graph::File(dir.join("model.onnx"));
        let broken = engine::Model::load(&library, &graph, &["input_ids"], "none", false).unwrap();
        let spare = Spare { dir, library, model: OnceLock::new() };
        Arc::get_mut(&mut local).unwrap().engine =
            Engine::Onnx { model: broken.into(), gpu: true, spare: Some(spare) };
        same(local.run(&tokens).unwrap());

        // The same through the queue, in the order that was asked for.
        let embedder = Embedder::Local(Running::start(local));
        same(embedder.embed(texts.map(str::to_owned).to_vec()).await.unwrap());
        let said = embedder.describe();
        assert_eq!((&said["texts"], &said["texts_gpu_failed_on"]), (&json!(3), &json!(6)));
    }
}
