//! Finds the lines of text in the map that the first model makes: for each point of a page, how
//! likely it is part of a line.

/// How likely a point must be part of a line, and a whole line on average. These and `GROW` are
/// the values the model was published with.
const POINT: f32 = 0.2;
const LINE: f32 = 0.45;
/// The model marks the core of each line, which is smaller than the line.
const GROW: f32 = 1.4;
const MOST: usize = 3000;

pub type Point = (f32, f32);

/// A rectangle around a line of text, which may be tilted.
#[derive(Clone, Copy, Debug)]
pub struct Line {
    pub center: Point,
    /// Along the line.
    pub width: f32,
    pub height: f32,
    /// Between -45 and 45 degrees, in radians. Positive angles go down to the right.
    pub angle: f32,
}

impl Line {
    pub fn scaled(self, by: f32) -> Self {
        let center = (self.center.0 * by, self.center.1 * by);
        Self { center, width: self.width * by, height: self.height * by, angle: self.angle }
    }

    /// The point that lies `along` and `down` from the upper left corner.
    pub fn at(&self, along: f32, down: f32) -> Point {
        let (sin, cos) = self.angle.sin_cos();
        let (x, y) = (along - self.width / 2.0, down - self.height / 2.0);
        (self.center.0 + x * cos - y * sin, self.center.1 + x * sin + y * cos)
    }
}

pub fn find(map: &[f32], width: usize, height: usize) -> Vec<Line> {
    let mut seen = vec![false; map.len()];
    let mut lines = Vec::new();
    let mut open = Vec::new();
    for start in 0..map.len() {
        if seen[start] || map[start] <= POINT {
            continue;
        }
        // The points of one spot. Only the first and last of each row can be on its outline.
        let (mut ends, mut sum, mut count) = (Vec::<(usize, usize, usize)>::new(), 0.0, 0);
        seen[start] = true;
        open.push(start);
        let top = start / width;
        while let Some(at) = open.pop() {
            let (x, y) = (at % width, at / width);
            sum += map[at];
            count += 1;
            if ends.len() <= y - top {
                ends.resize(y - top + 1, (usize::MAX, 0, 0));
            }
            let row = &mut ends[y - top];
            *row = (row.0.min(x), row.1.max(x), y);
            for ny in y.saturating_sub(1)..=(y + 1).min(height - 1) {
                for nx in x.saturating_sub(1)..=(x + 1).min(width - 1) {
                    let next = ny * width + nx;
                    if !seen[next] && map[next] > POINT {
                        seen[next] = true;
                        open.push(next);
                    }
                }
            }
        }
        if sum / (count as f32) < LINE || lines.len() >= MOST {
            continue;
        }
        let corners = ends.iter().filter(|(left, ..)| *left != usize::MAX).flat_map(|(l, r, y)| {
            let (l, r, y) = (*l as f32, *r as f32, *y as f32);
            [(l, y), (r + 1.0, y), (l, y + 1.0), (r + 1.0, y + 1.0)]
        });
        let Some(core) = smallest(&hull(corners.collect())) else { continue };
        if core.width.min(core.height) < 3.0 {
            continue;
        }
        let more = core.width * core.height * GROW / (2.0 * (core.width + core.height));
        lines.push(Line {
            width: core.width + 2.0 * more,
            height: core.height + 2.0 * more,
            ..core
        });
    }
    lines
}

/// The outline without dents, in order.
fn hull(mut points: Vec<Point>) -> Vec<Point> {
    points.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    points.dedup();
    let turn = |a: Point, b: Point, c: Point| (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0);
    let half = |points: &mut dyn Iterator<Item = Point>| {
        let mut side: Vec<Point> = Vec::new();
        for p in points {
            while side.len() > 1 && turn(side[side.len() - 2], side[side.len() - 1], p) <= 0.0 {
                side.pop();
            }
            side.push(p);
        }
        side.pop();
        side
    };
    let mut out = half(&mut points.iter().copied());
    out.extend(half(&mut points.iter().rev().copied()));
    out
}

/// The smallest rectangle around an outline. One of its sides lies on a side of the outline.
fn smallest(outline: &[Point]) -> Option<Line> {
    let mut best: Option<(f32, Line)> = None;
    for (i, a) in outline.iter().enumerate() {
        let b = outline[(i + 1) % outline.len()];
        let quarter = std::f32::consts::FRAC_PI_2;
        let mut angle = (b.1 - a.1).atan2(b.0 - a.0);
        angle -= (angle / quarter).round() * quarter;
        let (sin, cos) = angle.sin_cos();
        let (mut low, mut high) = ((f32::MAX, f32::MAX), (f32::MIN, f32::MIN));
        for (x, y) in outline {
            let (along, down) = (x * cos + y * sin, y * cos - x * sin);
            low = (low.0.min(along), low.1.min(down));
            high = (high.0.max(along), high.1.max(down));
        }
        let (width, height) = (high.0 - low.0, high.1 - low.1);
        if best.is_none_or(|(area, _)| width * height < area) {
            let (along, down) = ((low.0 + high.0) / 2.0, (low.1 + high.1) / 2.0);
            let center = (along * cos - down * sin, along * sin + down * cos);
            best = Some((width * height, Line { center, width, height, angle }));
        }
    }
    best.map(|(_, line)| line)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tilted_lines_are_found_and_specks_are_not() {
        let (width, height) = (400, 200);
        let mut map = vec![0.0; width * height];
        let want = Line { center: (200.0, 100.0), width: 300.0, height: 20.0, angle: 0.1 };
        for along in 0..600 {
            for down in 0..40 {
                let (x, y) = want.at(along as f32 / 2.0, down as f32 / 2.0);
                map[y as usize * width + x as usize] = 0.9;
            }
        }
        map[5 * width + 5] = 0.9;
        for x in 50..90 {
            // Large enough, but the model is not sure.
            (10..20).for_each(|y| map[y * width + x] = 0.3);
        }
        let found = find(&map, width, height);
        assert_eq!(found.len(), 1, "{found:?}");
        let grown = 300.0 * 20.0 * GROW / 320.0;
        assert!((found[0].angle - 0.1).abs() < 0.01, "{found:?}");
        assert!((found[0].width - 300.0 - grown).abs() < 4.0, "{found:?}");
        assert!((found[0].height - 20.0 - grown).abs() < 4.0, "{found:?}");
        assert!((found[0].center.0 - 200.0).abs() < 2.0, "{found:?}");
    }
}
