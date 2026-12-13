use super::Vector2;
use cgmath::vec2;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// Polylabel algorithm, translated and adapted freely form https://github.com/mapbox/polylabel

#[derive(Clone, Copy)]
struct PolyCell {
    p: Vector2,
    h: f32,   // half-size of square cell
    d: f32,   // signed distance from cell center to contour (+ inside, - outside)
    max: f32, // upper bound on distance within this cell: d + h * sqrt(2)
}

impl PolyCell {
    fn new(p: Vector2, h: f32, contour: &[Vector2]) -> PolyCell {
        let d = point_to_contour_signed_distance(p, contour);
        let max = d + h * std::f32::consts::SQRT_2;
        PolyCell { p, h, d, max }
    }
}

impl PartialEq for PolyCell {
    fn eq(&self, other: &Self) -> bool {
        self.max == other.max
    }
}

impl Eq for PolyCell {}

impl PartialOrd for PolyCell {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for PolyCell {
    fn cmp(&self, other: &Self) -> Ordering {
        self.max.total_cmp(&other.max)
    }
}

/// Computes the inner point farthest from a simple polygon `contour`,
/// together with its distance from the contour.
pub fn polylabel_simple(contour: &[Vector2], precision: f32) -> (Vector2, f32) {
    if contour.len() < 3 {
        return (vec2(0.0, 0.0), 0.0);
    }

    let (min, max) = super::bounding_box_2d(contour.iter().copied());

    let width = max.x - min.x;
    let height = max.y - min.y;
    if width <= 0.0 || height <= 0.0 {
        return ((min + max) / 2.0, 0.0);
    }

    let cell_size = width.min(height);
    let mut h = cell_size / 2.0;
    let mut queue = BinaryHeap::new();

    let mut x = min.x;
    while x < max.x {
        let mut y = min.y;
        while y < max.y {
            queue.push(PolyCell::new(vec2(x + h, y + h), h, &contour));
            y += cell_size;
        }
        x += cell_size;
    }

    // Seed with polygon centroid; if it falls outside (e.g. a concave shape), compare with bbox center
    let mut best_cell = centroid_cell(&contour);
    let bbox_cell = PolyCell::new(min + vec2(width / 2.0, height / 2.0), 0.0, &contour);
    if bbox_cell.d > best_cell.d {
        best_cell = bbox_cell;
    }

    let tol = precision.max(0.0);

    while let Some(cell) = queue.pop() {
        if cell.d > best_cell.d {
            best_cell = cell;
        }

        if cell.max - best_cell.d <= tol {
            continue;
        }

        h = cell.h / 2.0;
        queue.push(PolyCell::new(cell.p + vec2(-h, -h), h, &contour));
        queue.push(PolyCell::new(cell.p + vec2(h, -h), h, &contour));
        queue.push(PolyCell::new(cell.p + vec2(-h, h), h, &contour));
        queue.push(PolyCell::new(cell.p + vec2(h, h), h, &contour));
    }

    (best_cell.p, best_cell.d)
}

fn centroid_cell(pts: &[Vector2]) -> PolyCell {
    let mut area_x2 = 0.0;
    let mut acc = vec2(0.0, 0.0);

    let n = pts.len();
    for i in 0..n {
        let p = pts[i];
        let q = pts[(i + 1) % n];
        let cross = p.x * q.y - q.x * p.y;
        area_x2 += cross;
        acc += (p + q) * cross;
    }

    if area_x2.abs() < 1e-12 {
        return PolyCell::new(pts[0], 0.0, pts);
    }

    let factor = 1.0 / (3.0 * area_x2);
    PolyCell::new(factor * acc, 0.0, pts)
}

/// Signed distance from `p` to a closed polygon.
/// Positive means strictly inside; negative means outside.
fn point_to_contour_signed_distance(p: Vector2, pts: &[Vector2]) -> f32 {
    let mut dist = f32::INFINITY;
    let mut inside = false;

    let n = pts.len();
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];

        if (a.y > p.y) != (b.y > p.y) {
            let x_intersect = a.x + (p.y - a.y) * (b.x - a.x) / (b.y - a.y);
            if p.x < x_intersect {
                inside = !inside;
            }
        }

        let (_, d) = super::point_segment_distance(p, (a, b));
        if d < dist {
            dist = d;
        }
    }

    if inside { dist } else { -dist }
}
