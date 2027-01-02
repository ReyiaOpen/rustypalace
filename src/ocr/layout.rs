//! Puts the lines that were read on a page in the order a person reads them.

use super::boxes::Line;
use super::order;

/// A line without the tilt of the page.
#[derive(Clone, Debug)]
struct Placed {
    left: f32,
    right: f32,
    top: f32,
    bottom: f32,
    text: String,
}

impl Placed {
    fn height(&self) -> f32 {
        self.bottom - self.top
    }
}

fn median(numbers: impl Iterator<Item = f32>) -> f32 {
    let mut all: Vec<f32> = numbers.collect();
    all.sort_by(f32::total_cmp);
    all.get(all.len() / 2).copied().unwrap_or(0.0)
}

/// The text of a page, from lines whose letters are in the order they stand there. It comes with a line break after each line and an empty line between paragraphs.
pub fn text(lines: Vec<(Line, String)>) -> String {
    // Long lines show the tilt of a page best.
    let long = median(lines.iter().map(|(l, _)| l.width));
    let tilt = median(lines.iter().filter(|(l, _)| l.width >= long).map(|(l, _)| l.angle));
    let (sin, cos) = tilt.sin_cos();
    let from_right = order::from_right(lines.iter().map(|(_, text)| text.as_str()));
    // A page that is read from the right is laid out as its mirror image.
    let side = if from_right { -1.0 } else { 1.0 };
    let placed = lines.into_iter().map(|(line, text)| {
        let (x, y) = line.center;
        let (x, y) = (side * (x * cos + y * sin), y * cos - x * sin);
        let (w, h) = (line.width / 2.0, line.height / 2.0);
        let text = order::logical(&text, from_right);
        Placed { left: x - w, right: x + w, top: y - h, bottom: y + h, text }
    });
    let mut blocks = Vec::new();
    split(placed.collect(), &mut blocks);
    blocks.iter().map(|b| rows(b)).collect::<Vec<_>>().join("\n\n")
}

/// Takes the lines apart where a gap goes all the way through them: first between columns, and
/// where there are none, between one part of the page and the next.
fn split(mut lines: Vec<Placed>, blocks: &mut Vec<Vec<Placed>>) {
    if lines.len() < 2 {
        blocks.extend((!lines.is_empty()).then_some(lines));
        return;
    }
    let height = median(lines.iter().map(Placed::height));
    lines.sort_by(|a, b| a.left.total_cmp(&b.left));
    let mut edge = lines[0].right;
    let mut gutter: Option<(f32, usize)> = None;
    for (i, line) in lines.iter().enumerate().skip(1) {
        let gap = line.left - edge;
        // The cells of a table are short, and are better read row by row.
        let prose = |side: &[Placed]| {
            side.len() > 2 && median(side.iter().map(|l| l.right - l.left)) > 7.0 * height
        };
        if gap > 0.4 * height
            && gutter.is_none_or(|(widest, _)| gap > widest)
            && prose(&lines[..i])
            && prose(&lines[i..])
        {
            gutter = Some((gap, i));
        }
        edge = edge.max(line.right);
    }
    if let Some((_, at)) = gutter {
        let right = lines.split_off(at);
        split(lines, blocks);
        split(right, blocks);
        return;
    }
    lines.sort_by(|a, b| a.top.total_cmp(&b.top));
    let mut edge = lines[0].bottom;
    let mut widest: Option<(f32, usize)> = None;
    for (i, line) in lines.iter().enumerate().skip(1) {
        // The rectangles around lines are a little larger than the lines, so they can overlap.
        let gap = line.top - edge;
        if gap > 0.35 * height && widest.is_none_or(|(w, _)| gap > w) {
            widest = Some((gap, i));
        }
        edge = edge.max(line.bottom);
    }
    match widest {
        Some((_, at)) => {
            let below = lines.split_off(at);
            split(lines, blocks);
            split(below, blocks);
        }
        None => blocks.push(lines),
    }
}

/// Joins what stands side by side.
fn rows(lines: &[Placed]) -> String {
    let middle = |l: &Placed| (l.top + l.bottom) / 2.0;
    let mut lines: Vec<&Placed> = lines.iter().collect();
    lines.sort_by(|a, b| middle(a).total_cmp(&middle(b)));
    let mut rows: Vec<Vec<&Placed>> = Vec::new();
    for line in lines {
        match rows.last_mut() {
            Some(row)
                if row.iter().all(|other| {
                    let near = 0.5 * line.height().min(other.height());
                    (middle(line) - middle(other)).abs() < near
                }) =>
            {
                row.push(line);
            }
            _ => rows.push(vec![line]),
        }
    }
    let join = |mut row: Vec<&Placed>| {
        row.sort_by(|a, b| a.left.total_cmp(&b.left));
        row.iter().map(|l| l.text.as_str()).collect::<Vec<_>>().join(" ")
    };
    rows.into_iter().map(join).collect::<Vec<_>>().join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Lines at a place, of a width, on a page that is tilted.
    fn page(tilt: f32, lines: &[(f32, f32, f32, &str)]) -> String {
        let (sin, cos) = tilt.sin_cos();
        let turn = |(x, y): (f32, f32)| (x * cos - y * sin, x * sin + y * cos);
        let line = |&(left, top, width, text): &(f32, f32, f32, &str)| {
            let center = turn((left + width / 2.0, top + 10.0));
            (Line { center, width, height: 20.0, angle: tilt }, text.to_owned())
        };
        text(lines.iter().rev().map(line).collect())
    }

    #[test]
    fn columns_are_read_one_after_the_other() {
        let lines = [
            (100.0, 0.0, 700.0, "The title"),
            (0.0, 60.0, 400.0, "one"),
            (0.0, 82.0, 390.0, "two"),
            (0.0, 104.0, 400.0, "three"),
            (450.0, 60.0, 400.0, "four"),
            (450.0, 82.0, 400.0, "five"),
            (450.0, 126.0, 380.0, "six"),
        ];
        for tilt in [0.0, 0.03, -0.03] {
            assert_eq!(page(tilt, &lines), "The title\n\none\ntwo\nthree\n\nfour\nfive\n\nsix");
        }
    }

    #[test]
    fn tables_are_read_row_by_row() {
        let lines = [
            (0.0, 0.0, 60.0, "Year"),
            (300.0, 2.0, 60.0, "Rent"),
            (0.0, 22.0, 50.0, "2026"),
            (300.0, 21.0, 50.0, "1200"),
            (0.0, 44.0, 50.0, "2027"),
            (300.0, 45.0, 50.0, "1350"),
        ];
        assert_eq!(page(0.01, &lines), "Year Rent\n2026 1200\n2027 1350");
    }

    #[test]
    fn pages_from_the_right_start_there() {
        // The letters are written here as they stand on the page.
        let lines = [
            (450.0, 0.0, 400.0, "תחא"),
            (450.0, 22.0, 400.0, "םייתש"),
            (450.0, 44.0, 400.0, "שולש"),
            (0.0, 0.0, 400.0, "עברא"),
            (0.0, 22.0, 400.0, "שמח"),
            (0.0, 44.0, 400.0, "2026"),
        ];
        assert_eq!(page(0.02, &lines), "אחת\nשתיים\nשלוש\n\nארבע\nחמש\n2026");
    }

    #[test]
    fn an_empty_page_has_no_text() {
        assert_eq!(text(vec![]), "");
    }
}
