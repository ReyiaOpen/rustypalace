//! Draws the pages of a PDF.

use anyhow::{Context, Result, anyhow, ensure};
use hayro::hayro_interpret::InterpreterSettings;
use hayro::hayro_syntax::Pdf;
use hayro::vello_cpu::color::palette::css::WHITE;
use hayro::{PixmapSettings, RenderCache, RenderSettings, render};

use super::Picture;

/// Points to an inch. Common scans have 200 or 300.
const DENSITY: f32 = 200.0;
/// The longest side of a picture. Some scans say that their pages are metres long.
const LONGEST: f32 = 3000.0;

pub struct Pages(Pdf);

impl Pages {
    pub fn open(raw: &[u8]) -> Result<Self> {
        Ok(Self(Pdf::new(raw.to_vec()).map_err(|e| anyhow!("{e:?}"))?))
    }

    /// Draws a page. The first has the number 0.
    pub fn draw(&self, number: usize) -> Result<Picture> {
        let page = self.0.pages().get(number).context("the PDF has fewer pages than it says")?;
        let (width, height) = page.render_dimensions();
        ensure!(width >= 1.0 && height >= 1.0, "the page has no size");
        let scale = (DENSITY / 72.0).min(LONGEST / width.max(height));
        let size = PixmapSettings { x_scale: scale, y_scale: scale, bg_color: WHITE };
        let (reading, drawing) = (InterpreterSettings::default(), RenderSettings::default());
        let drawn = render(page, &RenderCache::new(), &reading, &drawing, &size);
        // The page is white where nothing is drawn, so no point is transparent.
        let points = drawn.data().iter().map(|p| [p.r, p.g, p.b]).collect();
        Ok(Picture { width: drawn.width().into(), height: drawn.height().into(), points })
    }
}
