//! Finds, installs and runs ONNX Runtime, on the CPU or on an NVIDIA GPU.
//!
//! The library is loaded when the program runs, so one program works with and without it. The
//! packages come from PyPI, where Microsoft and NVIDIA publish them, and each has a known hash.

use std::ffi::{CStr, CString};
use std::path::{Path, PathBuf};
use std::ptr::{NonNull, null, null_mut};
use std::sync::OnceLock;

use anyhow::{Context, Result, bail, ensure};
use ort::AsPointer;
use ort::ep::{self, ArenaExtendStrategy};
use ort::session::Session;
use ort::session::builder::SessionBuilder;
use ort::value::{DynValue, Tensor};
use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt;

use crate::config::Settings;

/// Kind, platform, address, size and SHA-256 of every package.
const PACKAGES: &str = include_str!("engine.tsv");
const LIBRARY: &str =
    if cfg!(target_os = "macos") { "libonnxruntime.dylib" } else { "libonnxruntime.so" };
const CUDA_PLUGIN: &str = "libonnxruntime_providers_cuda.so";

/// Which build of ONNX Runtime to install.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Build {
    /// Runs on any machine (about 30 MB).
    Cpu,
    /// For NVIDIA GPUs from the GTX 16 and RTX 20 series on, with driver 580 or later. Brings the
    /// CUDA 13 libraries (about 1.3 GB).
    Cuda,
    /// The same with CUDA 12 (about 2 GB), for GPUs from the GTX 10 series and the
    /// Quadro P series on, with driver 525 or later.
    Cuda12,
}

impl Build {
    const ALL: [Self; 3] = [Self::Cuda, Self::Cuda12, Self::Cpu];

    fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
            Self::Cuda12 => "cuda12",
        }
    }
}

struct Package {
    url: &'static str,
    size: u64,
    sha256: &'static str,
}

fn packages(build: Build) -> Vec<Package> {
    let platform = format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH);
    let mut out = Vec::new();
    for line in PACKAGES.lines() {
        let fields: Vec<&str> = line.split('\t').collect();
        if let [kind, on, url, size, sha256] = fields[..]
            && kind == build.name()
            && on == platform
        {
            out.push(Package { url, size: size.parse().unwrap_or(0), sha256 });
        }
    }
    out
}

fn cache() -> PathBuf {
    dirs::cache_dir().unwrap_or_default().join("rustypalace")
}

/// Names the build that was installed last, which is the one to use.
fn choice() -> PathBuf {
    cache().join("onnxruntime-build")
}

/// The folder that `build` is installed in. Its name holds a part of the packages' hashes, so a
/// later version of this program does not use older files.
fn folder(build: Build) -> PathBuf {
    let all: String = packages(build).iter().map(|p| p.sha256).collect();
    let digest = hex::encode(Sha256::digest(all));
    let name = format!("onnxruntime-{}-{}", build.name(), &digest[..12]);
    cache().join(name)
}

/// Tries again when a server is busy for a moment.
async fn get(url: &str) -> Result<reqwest::Response> {
    for seconds in [2, 8] {
        let response = reqwest::get(url).await?;
        let status = response.status();
        if !status.is_server_error() && status != reqwest::StatusCode::TOO_MANY_REQUESTS {
            return Ok(response.error_for_status()?);
        }
        tracing::info!("{url} answered {status}; trying again in {seconds} s");
        tokio::time::sleep(std::time::Duration::from_secs(seconds)).await;
    }
    Ok(reqwest::get(url).await?.error_for_status()?)
}

/// Downloads `url` to `to`, and leaves nothing there unless its hash is the expected one.
pub async fn download(url: &str, sha256: &str, to: &Path) -> Result<()> {
    let name = url.rsplit('/').next().unwrap_or(url);
    let partial = to.with_extension(format!("{}.part", std::process::id()));
    let fetched = async {
        let mut response = get(url).await?;
        let mut file = tokio::fs::File::create(&partial).await?;
        let mut hash = Sha256::new();
        while let Some(part) = response.chunk().await.context("the download was cut off")? {
            hash.update(&part);
            file.write_all(&part).await?;
        }
        file.sync_all().await?;
        let digest = hex::encode(hash.finalize());
        ensure!(digest == sha256, "{name} has an unexpected hash: {digest}");
        tokio::fs::rename(&partial, to).await?;
        anyhow::Ok(())
    };
    let fetched = fetched.await;
    if fetched.is_err() {
        let _ = tokio::fs::remove_file(&partial).await;
    }
    fetched
}

/// The name to store a packaged file under, or `None` for one that is not needed.
fn wanted(path: &str) -> Option<&str> {
    let name = path.rsplit('/').next()?;
    if path.starts_with("onnxruntime/capi/") {
        return match name {
            CUDA_PLUGIN | "libonnxruntime_providers_shared.so" => Some(name),
            _ if name.starts_with("libonnxruntime.") => Some(LIBRARY),
            _ => None,
        };
    }
    let library = path.starts_with("nvidia/") && name.starts_with("lib") && name.contains(".so");
    (library && !name.starts_with("libnvblas")).then_some(name)
}

fn unpack(package: &Path, into: &Path) -> Result<()> {
    let mut archive = zip::ZipArchive::new(std::fs::File::open(package)?)?;
    for i in 0..archive.len() {
        let mut entry = archive.by_index(i)?;
        let Some(name) = wanted(&entry.name()?).map(str::to_owned) else { continue };
        std::io::copy(&mut entry, &mut std::fs::File::create(into.join(name))?)?;
    }
    Ok(())
}

/// Installs a build if it is missing, and uses it from now on.
pub async fn install(build: Build) -> Result<PathBuf> {
    let to = fetch(build).await?;
    std::fs::write(choice(), build.name())?;
    Ok(to)
}

/// Downloads a build and puts it in place whole.
async fn fetch(build: Build) -> Result<PathBuf> {
    let to = folder(build);
    if to.join(LIBRARY).is_file() {
        return Ok(to);
    }
    let packages = packages(build);
    ensure!(
        !packages.is_empty(),
        "there is no {} build for {} on {}",
        build.name(),
        std::env::consts::OS,
        std::env::consts::ARCH
    );
    let parent = to.parent().context("there is no folder for caches")?;
    std::fs::create_dir_all(parent)?;
    let work = parent.join(format!(".onnxruntime-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&work);
    std::fs::create_dir(&work)?;
    let done = async {
        for (i, p) in packages.iter().enumerate() {
            let name = p.url.rsplit('/').next().unwrap_or(p.url);
            let mb = p.size.div_ceil(1_000_000);
            eprintln!("Downloading {} of {}: {name} ({mb} MB)", i + 1, packages.len());
            let file = work.join("package.whl");
            download(p.url, p.sha256, &file).await?;
            let into = work.clone();
            tokio::task::spawn_blocking(move || {
                unpack(&file, &into)?;
                std::fs::remove_file(file)?;
                anyhow::Ok(())
            })
            .await??;
        }
        ensure!(work.join(LIBRARY).is_file(), "the package holds no {LIBRARY}");
        std::fs::rename(&work, &to).with_context(|| format!("cannot write {}", to.display()))
    };
    let done = done.await;
    if done.is_err() {
        let _ = std::fs::remove_dir_all(&work);
    }
    done.map(|()| to)
}

/// An ONNX Runtime library on this machine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Library {
    pub path: PathBuf,
    /// Whether it can use a GPU.
    pub cuda: bool,
}

/// The library to use: the one that was named, or else the build that was installed last.
pub fn find(settings: &Settings) -> Result<Option<Library>> {
    if let Some(path) = &settings.onnxruntime {
        let path = if path.is_dir() { path.join(LIBRARY) } else { path.clone() };
        ensure!(path.is_file(), "there is no ONNX Runtime library at {}", path.display());
        let cuda = path.with_file_name(CUDA_PLUGIN).is_file();
        return Ok(Some(Library { path, cuda }));
    }
    let chosen = std::fs::read_to_string(choice()).unwrap_or_default();
    let mut builds = Build::ALL.map(|build| (build.name() != chosen.trim(), build));
    builds.sort_by_key(|(other, _)| *other);
    let library = |build| Library { path: folder(build).join(LIBRARY), cuda: build != Build::Cpu };
    Ok(builds.into_iter().map(|(_, build)| library(build)).find(|l| l.path.is_file()))
}

/// Whether this machine seems to have an NVIDIA GPU: its driver makes the first file, and WSL 2 the
/// second.
pub fn has_driver() -> bool {
    ["/dev/nvidiactl", "/usr/lib/wsl/lib/libcuda.so.1"].iter().any(|p| Path::new(p).exists())
}

/// Why a GPU cannot be used, in words that say what to do.
pub fn gpu_problem(e: &anyhow::Error) -> String {
    let why = format!("{e:#}");
    let has = |part: &str| why.contains(part);
    if has("libcuda.so.1: cannot open") {
        "there is no NVIDIA driver on this machine (libcuda.so.1 is missing)".into()
    } else if has("driver version is insufficient") {
        "the NVIDIA driver is missing, or too old for this build. `rustypalace engine install \
         cuda` needs driver 580 or later, and `cuda12` needs 525 or later"
            .into()
    } else if has("no CUDA-capable device") {
        "the NVIDIA driver finds no GPU".into()
    } else if has("no kernel image is available") {
        "the GPU is too old for this build. `rustypalace engine install cuda12` works from the \
         GTX 10 and Quadro P series on"
            .into()
    } else {
        why.trim().to_owned()
    }
}

/// Loads the libraries that lie beside the CUDA plugin, so that it finds them. One that needs
/// another which is not loaded yet fails at first, so what is left is tried again.
fn load_neighbours(library: &Path) {
    let Some(folder) = library.parent() else { return };
    let mut left: Vec<PathBuf> = std::fs::read_dir(folder)
        .map(|entries| entries.flatten().map(|e| e.path()).collect())
        .unwrap_or_default();
    left.retain(|p| {
        let name = p.file_name().unwrap_or_default().to_string_lossy();
        name.contains(".so") && ["libcu", "libnv"].iter().any(|start| name.starts_with(start))
    });
    left.sort_unstable();
    loop {
        let before = left.len();
        left.retain(|path| ort::util::preload_dylib(path).is_err());
        if left.is_empty() || left.len() == before {
            break;
        }
    }
    for path in left {
        tracing::debug!("cannot load {}", path.display());
    }
}

/// One process can load one library.
fn environment(library: &Library) -> Result<&'static ort::environment::Environment> {
    static LOADED: OnceLock<(PathBuf, Result<ort::environment::Environment, String>)> =
        OnceLock::new();
    let (path, loaded) = LOADED.get_or_init(|| {
        if library.cuda {
            load_neighbours(&library.path);
        }
        let loaded = ort::init_from(&library.path)
            .map_err(|e| e.to_string())
            .and_then(|b| b.with_telemetry(false).build().map_err(|e| e.to_string()));
        (library.path.clone(), loaded)
    });
    ensure!(*path == library.path, "another ONNX Runtime library is in use");
    match loaded {
        Ok(environment) => Ok(environment),
        Err(e) => bail!("cannot load {}: {e}", library.path.display()),
    }
}

/// Where a model's graph is.
pub enum Graph {
    File(PathBuf),
    /// The graph itself, and the folder that holds its weights.
    Memory(Vec<u8>, PathBuf),
}

/// A model loaded in ONNX Runtime.
pub struct Model {
    session: Session,
    inputs: Vec<CString>,
    output: CString,
}

fn plain<T>(e: ort::Error<T>) -> anyhow::Error {
    anyhow::anyhow!("{e}")
}

impl Model {
    pub fn load(
        library: &Library,
        graph: &Graph,
        inputs: &[&str],
        output: &str,
        gpu: bool,
    ) -> Result<Self> {
        let mut builder = SessionBuilder::new(environment(library)?)
            .map_err(plain)?
            // Texts are spread over threads instead, which is faster than sharing out each one.
            .with_intra_threads(1)
            .map_err(plain)?
            // Turns compressed weights into plain numbers once. It gives the same vectors twice
            // as fast.
            .with_quant_qdq(false)
            .map_err(plain)?;
        if gpu {
            let cuda = ep::CUDA::default()
                .with_arena_extend_strategy(ArenaExtendStrategy::SameAsRequested)
                .build()
                .error_on_failure();
            builder = builder.with_execution_providers([cuda]).map_err(plain)?;
        } else {
            // The arena would keep the memory of the longest text for good.
            let cpu = ep::CPU::default().with_arena_allocator(false).build();
            builder = builder.with_execution_providers([cpu]).map_err(plain)?;
        }
        let session = match graph {
            Graph::File(path) => builder.commit_from_file(path),
            Graph::Memory(bytes, weights) => {
                let key = "session.model_external_initializers_file_folder_path";
                let folder = weights.to_str().context("the folder's name is not valid text")?;
                let mut builder = builder.with_config_entry(key, folder).map_err(plain)?;
                builder.commit_from_memory(bytes)
            }
        };
        let session = session.map_err(plain)?;
        let known = |name: &str| session.inputs().iter().any(|i| i.name() == name);
        ensure!(inputs.iter().all(|i| known(i)), "the model has other inputs than expected");
        let inputs = inputs.iter().map(|i| CString::new(*i)).collect::<Result<_, _>>()?;
        Ok(Self { session, inputs, output: CString::new(output)? })
    }

    /// Runs `rows` texts of `length` tokens. There is one list of numbers for each input. Returns
    /// the shape of the output, and its numbers.
    pub fn run(
        &self,
        rows: usize,
        length: usize,
        inputs: Vec<Vec<i64>>,
    ) -> Result<(Vec<usize>, Vec<f32>)> {
        let mut tensors = Vec::with_capacity(inputs.len());
        for input in inputs {
            tensors.push(Tensor::from_array(([rows, length], input)).map_err(plain)?.into_dyn());
        }
        self.call(&tensors)
    }

    /// Runs a picture: the number of pictures, colours, rows and columns, and then the numbers.
    pub fn run_picture(
        &self,
        shape: [usize; 4],
        numbers: Vec<f32>,
    ) -> Result<(Vec<usize>, Vec<f32>)> {
        self.call(&[Tensor::from_array((shape, numbers)).map_err(plain)?.into_dyn()])
    }

    fn call(&self, tensors: &[DynValue]) -> Result<(Vec<usize>, Vec<f32>)> {
        ensure!(tensors.len() == self.inputs.len(), "the model takes {} inputs", self.inputs.len());
        let names: Vec<_> = self.inputs.iter().map(|n| n.as_ptr()).collect();
        let values: Vec<_> = tensors.iter().map(|t| t.ptr()).collect();
        let outputs = [self.output.as_ptr()];
        let mut output = null_mut();
        let api = ort::api();
        // `Session::run` needs the session to itself. ONNX Runtime lets threads share one, so this
        // calls it directly.
        // SAFETY: every pointer is valid until the call returns, and the counts match the lists.
        // `Run` may be called by several threads at once, and does not change the session.
        let status = unsafe {
            (api.Run)(
                self.session.ptr().cast_mut(),
                null(),
                names.as_ptr(),
                values.as_ptr(),
                values.len(),
                outputs.as_ptr(),
                1,
                &mut output,
            )
        };
        if !status.0.is_null() {
            // SAFETY: the status is not null, and is freed once, after its message was copied.
            let why = unsafe {
                let why = CStr::from_ptr((api.GetErrorMessage)(status.0));
                let why = why.to_string_lossy().into_owned();
                (api.ReleaseStatus)(status.0);
                why
            };
            bail!("ONNX Runtime failed: {why}");
        }
        let output = NonNull::new(output).context("the model returned nothing")?;
        // SAFETY: the call succeeded, so this is a value that is ours to free.
        let output: DynValue =
            unsafe { DynValue::from_ptr(output, Some(self.session.allocator())) };
        let (shape, numbers) = output.try_extract_tensor::<f32>().map_err(plain)?;
        Ok((shape.iter().map(|n| *n as usize).collect(), numbers.to_vec()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packages_are_pinned() {
        for line in PACKAGES.lines() {
            let fields: Vec<&str> = line.split('\t').collect();
            assert_eq!(fields.len(), 5, "{line}");
            assert!(fields[2].starts_with("https://files.pythonhosted.org/packages/"), "{line}");
            assert!(fields[2].ends_with(".whl") && fields[4].len() == 64, "{line}");
            assert!(fields[3].parse::<u64>().unwrap() > 1_000_000, "{line}");
        }
    }

    #[test]
    fn only_needed_files_are_unpacked() {
        assert_eq!(wanted("onnxruntime/capi/libonnxruntime.so.1.32.0"), Some("libonnxruntime.so"));
        assert_eq!(wanted("nvidia/cu13/lib/libcublas.so.13"), Some("libcublas.so.13"));
        for other in [
            "onnxruntime/capi/libonnxruntime_providers_tensorrt.so",
            "onnxruntime/capi/training/x.py",
            "nvidia/cu13/lib/libnvblas.so.13",
            "nvidia/cu13/include/cudnn.h",
        ] {
            assert_eq!(wanted(other), None, "{other}");
        }
    }
}
