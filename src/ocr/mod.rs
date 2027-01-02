//! Reads the text in pictures of pages, such as the pages of a scanned PDF.
//!
//! Two models do the work, both from PP-OCRv6 (<https://github.com/PaddlePaddle/PaddleOCR>). The
//! first finds the lines of text on a page, and the second reads one line at a time. They know 50
//! languages: English, Danish and most others with Latin letters, Chinese and Japanese.

mod boxes;
mod layout;
mod order;
mod pages;

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use tract_onnx::prelude::*;

use crate::config::Settings;
use crate::engine::{self, Graph, Library};
use boxes::Line;
pub use pages::Pages;

/// Raised when more can be read than before, so that files without text are looked at again.
pub const VERSION: i64 = 1;

const URL: &str = "https://huggingface.co/PaddlePaddle";
/// Folder there, revision, file, name here and SHA-256.
const FILES: [(&str, &str, &str, &str, &str); 3] = [
    (
        "PP-OCRv6_small_det_onnx",
        "28fe5895c24fd108c19eb3e8479f4ab385fbfc62",
        "inference.onnx",
        "find.onnx",
        "d73e0058b7a8086bbd57f3d10b8bcd4ff95363f67e06e2762b5e814fe9c9410e",
    ),
    (
        "PP-OCRv6_small_rec_onnx",
        "b8f84f0b80c529de40b4fbb3544b84fa7233a513",
        "inference.onnx",
        "read.onnx",
        "5435fd747c9e0efe15a96d0b378d5bd157e9492ed8fd80edf08f30d02fa24634",
    ),
    (
        "PP-OCRv6_small_rec_onnx",
        "b8f84f0b80c529de40b4fbb3544b84fa7233a513",
        "inference.yml",
        "read.yml",
        "ab078671bb49f06228eadccd34f1bb501e157f7a047095ffb943ba81512c77d1",
    ),
];

/// The sides of the picture in which lines are looked for: one for pages up to about A4, and one
/// for larger pages. With these, small print of 6 points is still found, and twice the size takes
/// four times as long. Pages that do not fill the picture get an empty margin.
const SIDES: [(usize, usize); 2] = [(704, 960), (1152, 1600)];
const LARGE: usize = 2600;
/// The second model reads lines of this height.
const HEIGHT: usize = 48;
/// And of one of these widths. The longest is 60 times as long as it is high.
const WIDTHS: [usize; 9] = [96, 192, 320, 480, 720, 1024, 1440, 2048, 2880];
/// Lines that the model is less sure of are left out. They are mostly stains and drawings.
const SURE: f32 = 0.5;
/// How likely a space must be. The model often sees a narrow one, but is surer that there is no
/// letter. In test scans this puts back all that were missing, and adds none.
const SPACE: f32 = 0.03;

/// A picture of a page, with red, green and blue for each point.
pub struct Picture {
    pub width: usize,
    pub height: usize,
    pub points: Vec<[u8; 3]>,
}

impl Picture {
    /// The colour at a place between points.
    fn at(&self, x: f32, y: f32) -> [f32; 3] {
        let x = x.clamp(0.0, (self.width - 1) as f32);
        let y = y.clamp(0.0, (self.height - 1) as f32);
        let (left, top) = (x as usize, y as usize);
        let (right, below) = ((left + 1).min(self.width - 1), (top + 1).min(self.height - 1));
        let (fx, fy) = (x - left as f32, y - top as f32);
        let point = |x: usize, y: usize| self.points[y * self.width + x];
        let (a, b, c, d) =
            (point(left, top), point(right, top), point(left, below), point(right, below));
        std::array::from_fn(|i| {
            let mix = |a: u8, b: u8, f: f32| f32::from(a) * (1.0 - f) + f32::from(b) * f;
            mix(a[i], b[i], fx) * (1.0 - fy) + mix(c[i], d[i], fx) * fy
        })
    }

    /// The average around a place, over `size` points in each direction.
    fn around(&self, x: f32, y: f32, size: f32) -> [f32; 3] {
        let steps = size.round().max(1.0) as usize;
        let mut sum = [0.0; 3];
        for i in 0..steps * steps {
            let part = |n: usize| ((n as f32 + 0.5) / steps as f32 - 0.5) * size;
            let color = self.at(x + part(i % steps), y + part(i / steps));
            (0..3).for_each(|c| sum[c] += color[c]);
        }
        sum.map(|s| s / (steps * steps) as f32)
    }

    /// Turned by a quarter to the right.
    fn turned(&self) -> Self {
        let point = |i: usize| {
            let (x, y) = (i % self.height, i / self.height);
            self.points[(self.height - 1 - x) * self.width + y]
        };
        let points = (0..self.points.len()).map(point).collect();
        Self { width: self.height, height: self.width, points }
    }
}

/// A plan for each size of picture, as height and width.
type Plans = Mutex<HashMap<(usize, usize), Arc<TypedRunnableModel>>>;

enum Net {
    /// Runs in the engine that is part of this program, which needs to know the size.
    BuiltIn {
        model: Box<InferenceModel>,
        plans: Plans,
    },
    Onnx(Box<engine::Model>),
}

impl Net {
    fn load(path: &Path, library: Option<&Library>) -> Result<Self> {
        if let Some(library) = library {
            let graph = Graph::File(path.to_owned());
            match engine::Model::load(library, &graph, &["x"], "fetch_name_0", false) {
                Ok(model) => return Ok(Self::Onnx(model.into())),
                Err(e) => tracing::warn!("ONNX Runtime is not used: {e:#}"),
            }
        }
        let onnx = tract_onnx::onnx().with_ignore_output_shapes(true).with_ignore_value_info(true);
        Ok(Self::BuiltIn { model: onnx.model_for_path(path)?.into(), plans: Plans::default() })
    }

    fn run(
        &self,
        width: usize,
        height: usize,
        numbers: Vec<f32>,
    ) -> Result<(Vec<usize>, Vec<f32>)> {
        let shape = [1, 3, height, width];
        let (model, plans) = match self {
            Self::Onnx(model) => return model.run_picture(shape, numbers),
            Self::BuiltIn { model, plans } => (model, plans),
        };
        let plan = match plans.lock().unwrap().entry((height, width)) {
            Entry::Occupied(plan) => plan.get().clone(),
            Entry::Vacant(place) => {
                let mut model = InferenceModel::clone(model);
                model.set_input_fact(0, f32::fact(shape).into())?;
                place.insert(model.into_optimized()?.into_runnable()?).clone()
            }
        };
        let input = Tensor::from_shape(&shape, &numbers)?.into_tvalue();
        let output = plan.run(tvec!(input))?.remove(0).into_tensor();
        let output = output.cast_to::<f32>()?.into_owned();
        // SAFETY: the tensor was just cast to this type.
        let values = unsafe { output.as_slice_unchecked::<f32>() };
        Ok((output.shape().to_vec(), values.to_vec()))
    }
}

pub struct Reader {
    find: Net,
    read: Net,
    letters: Vec<String>,
}

/// The reader, which is loaded when the first scanned page is found.
pub struct Scans {
    settings: Settings,
    reader: OnceLock<Result<Arc<Reader>, String>>,
}

impl Scans {
    pub fn new(settings: &Settings) -> Self {
        Self { settings: settings.clone(), reader: OnceLock::new() }
    }

    pub fn on(&self) -> bool {
        !self.settings.no_ocr
    }

    /// `None` when text recognition is turned off. Call this where a thread may wait.
    pub fn reader(&self) -> Result<Option<Arc<Reader>>> {
        if !self.on() {
            return Ok(None);
        }
        let load = || {
            let dir = tokio::runtime::Handle::try_current()?.block_on(files())?;
            Ok(Arc::new(Reader::load(&dir, engine::find(&self.settings)?.as_ref())?))
        };
        let load = || load().map_err(|e: anyhow::Error| format!("{e:#}"));
        self.reader.get_or_init(load).clone().map(Some).map_err(anyhow::Error::msg)
    }
}

/// The folder with the models, which are downloaded if they are missing.
pub async fn files() -> Result<PathBuf> {
    let dir = dirs::cache_dir().unwrap_or_default().join("rustypalace/pp-ocrv6-small");
    let missing: Vec<_> = FILES.iter().filter(|(.., name, _)| !dir.join(name).is_file()).collect();
    if !missing.is_empty() {
        tracing::info!("downloading the models that read scanned pages (31 MB)");
        tokio::fs::create_dir_all(&dir).await?;
    }
    for (folder, revision, file, name, sha256) in missing {
        let url = format!("{URL}/{folder}/resolve/{revision}/{file}");
        let to = dir.join(name);
        engine::download(&url, sha256, &to).await.with_context(|| format!("cannot get {url}"))?;
    }
    Ok(dir)
}

impl Reader {
    pub fn load(dir: &Path, library: Option<&Library>) -> Result<Self> {
        #[derive(serde::Deserialize)]
        struct Notes {
            #[serde(rename = "PostProcess")]
            after: After,
        }
        #[derive(serde::Deserialize)]
        struct After {
            character_dict: Vec<String>,
        }
        let notes = std::fs::read_to_string(dir.join("read.yml"))?;
        let notes: Notes = serde_yaml_ng::from_str(&notes)?;
        Ok(Self {
            find: Net::load(&dir.join("find.onnx"), library)?,
            read: Net::load(&dir.join("read.onnx"), library)?,
            letters: notes.after.character_dict,
        })
    }

    /// The text on a page.
    pub fn page(&self, page: Picture) -> Result<String> {
        let (mut lines, mut page) = (self.lines(&page)?, page);
        // Lines that stand upright belong to a page that lies on its side.
        let upright = lines.iter().filter(|l| l.height > 1.5 * l.width).count();
        if upright * 2 > lines.len() {
            page = page.turned();
            lines = self.lines(&page)?;
        }
        let (mut read, sure) = self.read(&page, &lines)?;
        if !lines.is_empty() && sure < 0.8 {
            let over = page.turned().turned();
            let (other, surer) = self.read(&over, &self.lines(&over)?)?;
            if surer > sure {
                read = other;
            }
        }
        Ok(layout::text(read))
    }

    fn lines(&self, page: &Picture) -> Result<Vec<Line>> {
        if page.width.min(page.height) < 16 {
            return Ok(vec![]);
        }
        let (short, long) = if page.width.max(page.height) > LARGE { SIDES[1] } else { SIDES[0] };
        let (width, height) = if page.width > page.height { (long, short) } else { (short, long) };
        let (pw, ph) = (page.width as f32, page.height as f32);
        let step = (pw / width as f32).max(ph / height as f32).max(1.0);
        // The model takes blue first, but was trained with these numbers in this order.
        const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
        const SPREAD: [f32; 3] = [0.229, 0.224, 0.225];
        let mut numbers = vec![0.0; 3 * width * height];
        for y in 0..height {
            for x in 0..width {
                let (px, py) = ((x as f32 + 0.5) * step, (y as f32 + 0.5) * step);
                let inside = px < pw && py < ph;
                let color = if inside { page.around(px - 0.5, py - 0.5, step) } else { [255.0; 3] };
                for c in 0..3 {
                    numbers[(c * height + y) * width + x] =
                        (color[2 - c] / 255.0 - MEAN[c]) / SPREAD[c];
                }
            }
        }
        let (shape, map) = self.find.run(width, height, numbers)?;
        ensure!(shape == [1, 1, height, width], "the model made a map of another size");
        Ok(boxes::find(&map, width, height).into_iter().map(|l| l.scaled(step)).collect())
    }

    /// Reads each line, and tells how sure the model is on average.
    fn read(&self, page: &Picture, lines: &[Line]) -> Result<(Vec<(Line, String)>, f32)> {
        let read = lines.par_iter().map(|line| Ok((*line, self.line(page, line)?)));
        let read: Vec<(Line, (String, f32))> = read.collect::<Result<_>>()?;
        let sum: f32 = read.iter().map(|(_, (_, sure))| sure).sum();
        let sure = sum / read.len().max(1) as f32;
        let kept = read.into_iter().filter(|(_, (text, sure))| *sure > SURE && !text.is_empty());
        Ok((kept.map(|(line, (text, _))| (line, text)).collect(), sure))
    }

    fn line(&self, page: &Picture, line: &Line) -> Result<(String, f32)> {
        let step = line.height / HEIGHT as f32;
        let long = (line.width / step).min(WIDTHS[8] as f32);
        // Few different widths, so that few plans are needed.
        let width = WIDTHS.into_iter().find(|w| *w as f32 >= long).unwrap_or(WIDTHS[8]);
        let mut numbers = vec![0.0; 3 * HEIGHT * width];
        for y in 0..HEIGHT {
            for x in 0..long.ceil() as usize {
                let along = (x as f32 + 0.5) * line.width / long;
                let (px, py) = line.at(along, (y as f32 + 0.5) * step);
                let color = page.around(px - 0.5, py - 0.5, step);
                for c in 0..3 {
                    numbers[(c * HEIGHT + y) * width + x] = color[2 - c] / 127.5 - 1.0;
                }
            }
        }
        let (shape, scores) = self.read.run(width, HEIGHT, numbers)?;
        // One more for "no letter", which is the first, and one for a space, which is the last.
        let kinds = self.letters.len() + 2;
        ensure!(shape.last() == Some(&kinds), "the model knows other letters than expected");
        let (mut text, mut sum, mut count, mut before) = (String::new(), 0.0, 0, 0);
        let mut space = 0.0f32;
        for scores in scores.chunks_exact(kinds) {
            let best = scores.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1));
            let (letter, score) = best.map_or((0, 0.0), |(i, s)| (i, *s));
            space = space.max(scores[kinds - 1]);
            if letter != 0 && letter != before {
                let read = self.letters.get(letter - 1).map_or(" ", String::as_str);
                if read != " " && space > SPACE && !text.ends_with(' ') {
                    text.push(' ');
                }
                text += read;
                space = 0.0;
                sum += score;
                count += 1;
            }
            before = letter;
        }
        Ok((text.trim().to_owned(), sum / count.max(1) as f32))
    }
}
