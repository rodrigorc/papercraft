use std::num::NonZeroU32;
use std::ops::ControlFlow;
use std::{cell::RefCell, rc::Rc};

use crate::ui::EdgeDrawKind;
use crate::util_3d;
use crate::util_gl::MLine3DStatus;
use cgmath::{Deg, Rad, prelude::*};
use easy_imgui_window::easy_imgui::Color;
use easy_imgui_window::easy_imgui_renderer::easy_imgui_opengl::Rgba;
use fxhash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};
use slotmap::{SlotMap, new_key_type};

use super::*;
mod file;
mod update;

// Which side of a cut will the flap be drawn, compare with face_sign
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum FlapSide {
    False,
    True,
    Hidden,
}

pub enum EdgeToggleFlapAction {
    Toggle,
    Hide,
    Set(FlapSide),
}

impl FlapSide {
    pub fn apply(self, action: EdgeToggleFlapAction, rim: bool) -> FlapSide {
        use FlapSide::*;
        match (self, action) {
            (_, EdgeToggleFlapAction::Set(next)) => next,

            // toggle
            (False, EdgeToggleFlapAction::Toggle) => {
                if rim {
                    Hidden
                } else {
                    True
                }
            }
            (True | Hidden, EdgeToggleFlapAction::Toggle) => False,
            (Hidden, EdgeToggleFlapAction::Hide) => False,
            // hide
            (True | False, EdgeToggleFlapAction::Hide) => Hidden,
        }
    }
    pub fn flap_visible(self, face_sign: bool) -> bool {
        matches!(
            (self, face_sign),
            (FlapSide::False, false) | (FlapSide::True, true)
        )
    }
    pub fn opposite(self) -> FlapSide {
        match self {
            FlapSide::False => FlapSide::True,
            FlapSide::True => FlapSide::False,
            FlapSide::Hidden => FlapSide::Hidden,
        }
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum RealEdgeStatus {
    Hidden,
    Joined,
    Cut(FlapSide),
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum EdgeStatus {
    Hidden,
    Joined,
    Cut(FlapSide),
    /// Is joined, but actually hidden because of `hidden_line_angle`
    SoftHidden,
}

impl EdgeStatus {
    pub fn is_hidden(&self) -> bool {
        match self {
            EdgeStatus::Hidden | EdgeStatus::SoftHidden => true,
            _ => false,
        }
    }
}

#[derive(Default, Debug, Copy, Clone, Eq, PartialEq)]
pub enum FlapStyle {
    Textured,
    #[default]
    HalfTextured,
    White,
    None,
}

#[derive(Default, Debug, Copy, Clone, Eq, PartialEq)]
pub enum FoldStyle {
    #[default]
    Full,
    FullAndOut,
    Out,
    In,
    InAndOut,
    None,
}

#[derive(Default, Debug, Copy, Clone, Eq, PartialEq)]
pub enum EdgeIdPosition {
    None,
    #[default]
    Outside,
    Inside,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum MoveInOrderDirection {
    Forward,
    Backward,
    Start,
    End,
}

new_key_type! {
    pub struct IslandKey;
}

// If we need an IslandKey, but we need to survive joins/cuts.
// It doesn't implement PartialEq,Eq because two different `IslandFaceKey` values may refer
// to the same island. The proper way to compare is to convert to `IslandKey` and compare that.
#[derive(Copy, Clone, Debug)]
pub struct IslandFaceKey(pub FaceIndex);

#[derive(Debug, Copy, Clone)]
pub struct JoinResult {
    pub i_edge: EdgeIndex,
    pub prev_root: FaceIndex,
    pub prev_rot: Rad<f32>,
    pub prev_loc: Vector2,
}

fn my_true() -> bool {
    true
}
fn default_fold_line_color() -> MyColor {
    MyColor(Color::BLACK)
}
fn default_fold_line_width() -> f32 {
    0.1
}

fn default_cut_line_color() -> MyColor {
    MyColor(Color::BLACK)
}
fn default_cut_line_width() -> f32 {
    0.1
}

fn default_tab_line_color() -> MyColor {
    MyColor(Color::BLACK)
}
fn default_tab_line_width() -> f32 {
    0.2
}

fn default_hidden_line_angle() -> f32 {
    3.0
}

fn default_edge_id_font_size() -> f32 {
    8.0
}

fn default_scene_bg_color() -> MyColor {
    MyColor(Color::new(0.21, 0.35, 0.29, 1.0))
}

fn default_paper_color() -> MyColor {
    MyColor(Color::WHITE)
}

fn default_paper_bg_color() -> MyColor {
    MyColor(Color::new(0.7, 0.7, 0.7, 1.0))
}

fn default_paper_highlight_color() -> MyColor {
    MyColor(Color::new(1.0, 0.0, 1.0, 0.9))
}

fn default_line3d_normal() -> LineConfig {
    LineConfig {
        thick: 1.0,
        color: Color::BLACK,
    }
}

fn default_line3d_rim() -> LineConfig {
    LineConfig {
        thick: 1.0,
        color: Color::YELLOW,
    }
}

fn default_line3d_rim_tab() -> LineConfig {
    LineConfig {
        thick: 5.0,
        color: Color::new(0.75, 0.75, 0.0, 1.0),
    }
}

fn default_line3d_cut() -> LineConfig {
    LineConfig {
        thick: 3.0,
        color: Color::WHITE,
    }
}

fn default_fold_pattern_mountain() -> DashPattern {
    DashPattern(vec![100, 0])
}

fn default_fold_pattern_valley() -> DashPattern {
    DashPattern(vec![5, 5])
}

#[derive(Debug, Clone, PartialEq)]
pub struct MyColor(pub Color);

impl MyColor {
    pub fn to_rgba(&self) -> Rgba {
        Rgba::new(self.0.r, self.0.g, self.0.b, self.0.a)
    }
}

// A dash pattern is a sequence of dash-space in 0.1 mm units
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct DashPattern(pub Vec<u32>);

#[derive(Debug, Clone, PartialEq)]
pub struct LineConfig {
    pub thick: f32,
    pub color: Color,
}

impl LineConfig {
    pub fn to_3dstatus(&self, def: &MLine3DStatus) -> MLine3DStatus {
        MLine3DStatus {
            thick: self.thick / 2.0,
            color: self.rgba(),
            ..*def
        }
    }
    pub fn rgba(&self) -> Rgba {
        Rgba::new(self.color.r, self.color.g, self.color.b, self.color.a)
    }
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct PaperOptions {
    pub scale: f32,
    pub page_size: (f32, f32),
    pub resolution: u32, //dpi
    pub pages: u32,
    pub page_cols: u32,
    pub margin: (f32, f32, f32, f32), //top, left, right, bottom
    #[serde(default = "my_true")]
    pub texture: bool,
    #[serde(default = "my_true")]
    pub tex_filter: bool,
    #[serde(default, rename = "tab_style")]
    pub flap_style: FlapStyle,
    #[serde(default)]
    pub flap_double: bool,
    #[serde(default)]
    pub fold_style: FoldStyle,
    #[serde(rename = "tab_width")]
    pub flap_width: f32,
    #[serde(rename = "tab_angle")]
    pub flap_angle: f32, //degrees
    pub fold_line_len: f32, //only for folds in & out
    #[serde(default = "default_fold_pattern_mountain")]
    pub fold_pattern_mountain: DashPattern,
    #[serde(default = "default_fold_pattern_valley")]
    pub fold_pattern_valley: DashPattern,
    #[serde(default, rename = "shadow_tab_alpha")]
    pub shadow_flap_alpha: f32, //0.0 - 1.0
    // Do not use LineConfig for compatibility with older models
    #[serde(default = "default_fold_line_color")]
    pub fold_line_color: MyColor,
    #[serde(default = "default_fold_line_width")]
    pub fold_line_width: f32, //only for folds in & out
    #[serde(default = "default_cut_line_color")]
    pub cut_line_color: MyColor,
    #[serde(default = "default_cut_line_width")]
    pub cut_line_width: f32, //for cuts without tab
    #[serde(default = "default_tab_line_color")]
    pub tab_line_color: MyColor,
    #[serde(default = "default_tab_line_width")]
    pub tab_line_width: f32, //for cuts with tab
    #[serde(default = "default_hidden_line_angle")]
    pub hidden_line_angle: f32, //degrees
    #[serde(default = "my_true")]
    pub show_self_promotion: bool,
    #[serde(default = "my_true")]
    pub show_page_number: bool,
    #[serde(default = "default_edge_id_font_size")]
    pub edge_id_font_size: f32,
    #[serde(default)]
    pub edge_id_position: EdgeIdPosition,
    #[serde(default)]
    pub island_name_only: bool,
    #[serde(default = "default_line3d_normal")]
    pub line3d_normal: LineConfig,
    #[serde(default = "default_line3d_rim")]
    pub line3d_rim: LineConfig,
    #[serde(default = "default_line3d_rim_tab")]
    pub line3d_rim_tab: LineConfig,
    #[serde(default = "default_line3d_cut")]
    pub line3d_cut: LineConfig,
    #[serde(default = "default_scene_bg_color")]
    pub scene_bg_color: MyColor,
    #[serde(default = "default_paper_bg_color")]
    pub paper_bg_color: MyColor,
    #[serde(default = "default_paper_color")]
    pub paper_color: MyColor,
    #[serde(default = "default_paper_highlight_color")]
    pub paper_highlight_color: MyColor,
}

impl Default for PaperOptions {
    fn default() -> Self {
        PaperOptions {
            scale: 1.0,
            page_size: (210.0, 297.0),
            resolution: 300,
            pages: 1,
            page_cols: 2,
            margin: (10.0, 10.0, 10.0, 10.0),
            texture: true,
            tex_filter: true,
            flap_style: FlapStyle::default(),
            flap_double: false,
            fold_style: FoldStyle::default(),
            flap_width: 5.0,
            flap_angle: 45.0,
            fold_line_len: 4.0,
            shadow_flap_alpha: 0.0,
            fold_line_color: default_fold_line_color(),
            fold_line_width: default_fold_line_width(),
            cut_line_color: default_cut_line_color(),
            cut_line_width: default_cut_line_width(),
            tab_line_color: default_tab_line_color(),
            tab_line_width: default_tab_line_width(),
            hidden_line_angle: default_hidden_line_angle(),
            show_self_promotion: true,
            show_page_number: true,
            edge_id_font_size: default_edge_id_font_size(),
            edge_id_position: EdgeIdPosition::default(),
            island_name_only: false,
            line3d_normal: default_line3d_normal(),
            line3d_rim: default_line3d_rim(),
            line3d_rim_tab: default_line3d_rim_tab(),
            line3d_cut: default_line3d_cut(),
            scene_bg_color: default_scene_bg_color(),
            paper_color: default_paper_color(),
            paper_bg_color: default_paper_bg_color(),
            paper_highlight_color: default_paper_highlight_color(),
            fold_pattern_mountain: default_fold_pattern_mountain(),
            fold_pattern_valley: default_fold_pattern_valley(),
        }
    }
}

#[derive(Debug, Copy, Clone)]
pub struct PageOffset {
    pub row: i32,
    pub col: i32,
    pub offset: Vector2,
}

const PAGE_SEP: f32 = 10.0; // Currently not configurable
//
impl PaperOptions {
    pub fn page_position(&self, page: u32) -> Vector2 {
        let page_cols = self.page_cols;
        let row = page / page_cols;
        let col = page % page_cols;
        self.row_col_position(row.cast_signed(), col.cast_signed())
    }
    fn row_col_position(&self, row: i32, col: i32) -> Vector2 {
        Vector2::new(
            (col as f32) * (self.page_size.0 + PAGE_SEP),
            (row as f32) * (self.page_size.1 + PAGE_SEP),
        )
    }
    pub fn is_in_page_fn(&self, page: u32) -> impl Fn(Vector2) -> (bool, Vector2) {
        let page_pos_0 = self.page_position(page);
        let page_size = Vector2::from(self.page_size);
        move |p: Vector2| {
            let r = p - page_pos_0;
            let is_in = r.x >= 0.0 && r.y >= 0.0 && r.x < page_size.x && r.y < page_size.y;
            (is_in, r)
        }
    }
    pub fn global_to_page(&self, pos: Vector2) -> PageOffset {
        let page_cols = self.page_cols;
        let page_size = Vector2::from(self.page_size);
        let col = ((pos.x / (page_size.x + PAGE_SEP)) as i32).clamp(0, page_cols.cast_signed());
        let row = ((pos.y / (page_size.y + PAGE_SEP)) as i32).max(0);

        let zero_pos = self.row_col_position(row, col);
        let offset = pos - zero_pos;
        PageOffset { row, col, offset }
    }
    pub fn page_to_global(&self, po: PageOffset) -> Vector2 {
        let zero_pos = self.row_col_position(po.row, po.col);
        zero_pos + po.offset
    }
    pub fn is_inside_canvas(&self, pos: Vector2) -> bool {
        let page_cols = self.page_cols;
        let page_rows = self.pages.div_ceil(self.page_cols);
        let page_size = Vector2::from(self.page_size);

        #[allow(clippy::if_same_then_else, clippy::needless_bool)]
        if pos.x < -(page_size.x + PAGE_SEP) {
            false
        } else if pos.y < -(page_size.y + PAGE_SEP) {
            false
        } else if pos.x > (page_cols + 1) as f32 * (page_size.x + PAGE_SEP) {
            false
        } else if pos.y > (page_rows + 1) as f32 * (page_size.y + PAGE_SEP) {
            false
        } else {
            true
        }
    }

    pub fn set_ui_defaults(&mut self) {
        self.scene_bg_color = default_scene_bg_color();
        self.line3d_normal = default_line3d_normal();
        self.line3d_rim = default_line3d_rim();
        self.line3d_rim_tab = default_line3d_rim_tab();
        self.line3d_cut = default_line3d_cut();
        self.paper_bg_color = default_paper_bg_color();
        self.paper_color = default_paper_color();
        self.paper_highlight_color = default_paper_highlight_color();
        self.margin = (10.0, 10.0, 10.0, 10.0);
    }

    pub fn fold_pattern(&self, kind: EdgeDrawKind) -> &DashPattern {
        match kind {
            EdgeDrawKind::Mountain => &self.fold_pattern_mountain,
            EdgeDrawKind::Valley => &self.fold_pattern_valley,
        }
    }
}

#[derive(Serialize, Deserialize)]
pub struct Papercraft {
    model: Model,
    #[serde(default)] //TODO: default not actually needed
    options: PaperOptions,
    edges: Vec<RealEdgeStatus>, // parallel to `EdgeIndex`
    #[serde(with = "super::ser::slot_map")]
    islands: SlotMap<IslandKey, Island>,

    #[serde(skip)]
    memo: Memoization,
    #[serde(skip)]
    edge_ids: Vec<Option<EdgeId>>, // parallel to `EdgeIndex`
}

/// The printable edge id, not to be confused with `EdgeIndex`
#[derive(Copy, Clone, Debug)]
pub struct EdgeId(NonZeroU32);

impl EdgeId {
    fn new(id: u32) -> EdgeId {
        EdgeId(NonZeroU32::new(id).unwrap())
    }
}

impl std::fmt::Display for EdgeId {
    fn fmt(&self, fmt: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.get().fmt(fmt)
    }
}

/// Describes a Flap shape.
#[derive(Debug, Copy, Clone, Default)]
pub struct FlapGeom {
    /// The tangent of the angle at the left side of the flap
    pub tan_0: f32,
    /// Ditto to the right side
    pub tan_1: f32,
    /// The width (or length, depending on you point of view) of the flap body.
    pub width: f32,
    /// Whether the flap is trapezoidal or triangular.
    pub triangular: bool,
}

#[derive(Debug, Clone)]
pub struct FlapEdgeData {
    i_edge: EdgeIndex,
    face_sign: bool,
    // Do not assume that these coordinates are the real ones in the paper, the movement of the island is not tracked.
    p0: Vector2,
    p1: Vector2,
}

impl FlapEdgeData {
    pub fn i_edge(&self) -> EdgeIndex {
        self.i_edge
    }
    pub fn face_sign(&self) -> bool {
        self.face_sign
    }
    // Do not expose p0/p1 for now, because they have an arbitraty transformation

    pub fn diff2(&self, other: &FlapEdgeData) -> (f32, f32) {
        let d1 = (self.p0 - other.p1).magnitude2();
        let d2 = (self.p1 - other.p0).magnitude2();
        (d1, d2)
    }
}

type FlatFaceFlapDimensions = FxHashMap<(FaceIndex, EdgeIndex), FlapGeom>;

#[derive(Clone)]
pub struct Perimeter {
    pub mx_inv: Matrix3,
    pub edges: Rc<[FlapEdgeData]>,
    // The polylabel (optimal point inside the polygon to place a label), is seldom needed, we compute it lazily
    pub polylabel: Rc<std::cell::Cell<Option<Vector2>>>,
}

#[derive(Default)]
struct Memoization {
    // This depends on the options, because of the scale, but not on the islands,
    // because it is computed as if both faces are joined.
    face_to_face_edge_matrix: RefCell<FxHashMap<(EdgeIndex, FaceIndex, FaceIndex), Matrix3>>,

    // This depends on the islands, but not on the options
    // Indexed by FaceIndex
    island_by_face: RefCell<Vec<IslandKey>>,

    // This depends on the options and the islands
    flat_face_flap_dimensions: RefCell<FxHashMap<IslandKey, FlatFaceFlapDimensions>>,

    // This depends on the islands, but not on the options
    island_perimeters: RefCell<FxHashMap<IslandKey, Perimeter>>,

    // This is computed directly from island_perimeters
    matching_edges: RefCell<FxHashMap<IslandKey, Rc<[EdgeIndex]>>>,
}

impl Memoization {
    fn invalidate_options(&self) {
        self.face_to_face_edge_matrix.borrow_mut().clear();
        self.flat_face_flap_dimensions.borrow_mut().clear();
        self.island_perimeters.borrow_mut().clear();
        self.matching_edges.borrow_mut().clear();
    }
    fn invalidate_islands(&self, islands: &[IslandKey]) {
        self.island_by_face.borrow_mut().clear();
        self.flat_face_flap_dimensions.borrow_mut().clear();

        let mut island_perimeters = self.island_perimeters.borrow_mut();
        let mut matching_edges = self.matching_edges.borrow_mut();
        for island in islands {
            island_perimeters.remove(island);
            matching_edges.remove(island);
        }
    }
}

type OrderedContour = Vec<(EdgeIndex, bool)>;

impl Papercraft {
    pub fn empty() -> Papercraft {
        Papercraft {
            model: Model::empty(),
            options: PaperOptions::default(),
            edges: Vec::new(),
            islands: SlotMap::with_key(),
            memo: Memoization::default(),
            edge_ids: Vec::new(),
        }
    }

    pub fn model(&self) -> &Model {
        &self.model
    }
    pub fn options(&self) -> &PaperOptions {
        &self.options
    }
    // Returns the old options
    pub fn set_options(
        &mut self,
        mut options: PaperOptions,
        relocate_pieces: bool,
    ) -> PaperOptions {
        let scale = options.scale / self.options.scale;
        // Compute positions relative to the nearest page
        let page_pos: Option<FxHashMap<_, _>> = if relocate_pieces {
            Some(
                self.islands
                    .iter()
                    .map(|(i_island, island)| {
                        let mut po = self.options.global_to_page(island.location());
                        po.offset *= scale;
                        (i_island, po)
                    })
                    .collect(),
            )
        } else {
            None
        };

        // Apply the new options
        std::mem::swap(&mut self.options, &mut options);
        // Invalidate the memoized values that may depend on any option
        self.memo.invalidate_options();

        // Apply the new positions
        if let Some(page_pos) = page_pos {
            for (i_island, po) in page_pos {
                let loc = self.options.page_to_global(po);
                if let Some(island) = self.island_by_key_mut(i_island) {
                    island.loc = loc;
                    island.recompute_matrix();
                }
            }
        }
        options
    }

    pub fn should_be_soft_hidden(options: &PaperOptions, edge: &Edge) -> bool {
        let angle_3d = edge.angle();
        Rad(angle_3d.0.abs()) < Rad::from(Deg(options.hidden_line_angle))
    }

    pub fn islands(&self) -> impl Iterator<Item = (IslandKey, &Island)> + '_ {
        self.islands.iter()
    }
    pub fn num_islands(&self) -> usize {
        self.islands.len()
    }

    /// orders islands by following their cut edges with a right-hand walk.
    /// scans each island's contour in stored winding order, backtracking when
    /// no unvisited neighboring island remains.
    /// * `start` - island to start ordering from
    pub fn adjacency_order_islands(
        &mut self,
        start: IslandKey,
    ) -> Option<FxHashMap<FaceIndex, IslandOrder>> {
        if !self.islands.contains_key(start) {
            return None;
        }
        // helper to store island edge data for backtracking
        struct Frame {
            island: IslandKey,
            edges: Vec<EdgeIndex>,
            next_edge: usize,
        }
        let island_keys: Vec<IslandKey> = self.islands.keys().collect();

        let mut visited = FxHashSet::default();
        let mut island_order = Vec::with_capacity(island_keys.len());
        // order contour edges from the island's winding
        let ordered_edges =
            |papercraft: &Papercraft, island: IslandKey, entry_edge: Option<EdgeIndex>| {
                let mut edges: Vec<_> = papercraft
                    .island_contour(island)
                    .into_iter()
                    .map(|(i_edge, _)| i_edge)
                    .collect();
                let contour_edges: FxHashSet<_> = edges.iter().copied().collect();
                // append non-contour edges afterward so every cut edge is considered
                let mut extra_edges: Vec<_> = papercraft
                    .island_edges(papercraft.island_by_key(island).unwrap())
                    .into_iter()
                    .filter(|i_edge| !contour_edges.contains(i_edge))
                    .collect();
                // sort extra edges to keep traversal deterministic
                extra_edges.sort_by_key(|&i_edge| usize::from(i_edge));
                edges.extend(extra_edges);
                // find edge used to enter island
                let start = entry_edge
                    .and_then(|i_edge| edges.iter().position(|&edge| edge == i_edge))
                    .map_or(0, |index| (index + 1) % edges.len().max(1));
                // set starting point of edge list to one next to entry edge
                edges
                    .iter()
                    .cycle()
                    .skip(start)
                    .take(edges.len())
                    .copied()
                    .collect()
            };
        // start the walk at given island
        for component_start in std::iter::once(start).chain(island_keys.iter().copied()) {
            if !visited.insert(component_start) {
                continue;
            }
            island_order.push(component_start);
            // keep the current island and its next edge for backtracking
            let mut stack = vec![Frame {
                island: component_start,
                edges: ordered_edges(self, component_start, None),
                next_edge: 0,
            }];
            while let Some(frame) = stack.last_mut() {
                // pop the island when all of its edges have been checked
                let Some(&i_edge) = frame.edges.get(frame.next_edge) else {
                    stack.pop();
                    continue;
                };
                frame.next_edge += 1;
                // ignore edges that do not connect two faces
                let (face_a, Some(face_b)) = self.model[i_edge].faces() else {
                    continue;
                };
                let island_a = self.island_by_face(face_a);
                let island_b = self.island_by_face(face_b);
                let next_island = if island_a == frame.island {
                    island_b
                } else if island_b == frame.island {
                    island_a
                } else {
                    continue;
                };
                if !visited.insert(next_island) {
                    continue;
                }
                // list new island and continue walking from the entry edge
                island_order.push(next_island);
                stack.push(Frame {
                    island: next_island,
                    edges: ordered_edges(self, next_island, Some(i_edge)),
                    next_edge: 0,
                });
            }
        }

        let prev_order = self.gather_current_island_order();
        for (order, island) in island_order.into_iter().enumerate() {
            self.island_by_key_mut(island).unwrap().order = IslandOrder(order as i32, 0);
        }
        Some(prev_order)
    }

    fn gather_current_island_order(&self) -> FxHashMap<FaceIndex, IslandOrder> {
        // Return all the orders, not just the changes, because when one changes all are all reindexed
        let mut res = FxHashMap::default();
        for island in self.islands.values() {
            let k = island.root;
            let v = island.order;
            res.insert(k, v);
        }
        res
    }

    pub fn move_islands_in_order(
        &mut self,
        i_islands: &[IslandKey],
        direction: MoveInOrderDirection,
    ) -> Option<FxHashMap<FaceIndex, IslandOrder>> {
        if i_islands.is_empty() {
            return None;
        }

        // Movements by-one should keep the separation between selected islands.
        // That is, if some of the islands is the first/last, don't move past the end.
        match direction {
            MoveInOrderDirection::Backward => {
                if i_islands.iter().any(|i| {
                    let Some(island) = self.island_by_key(*i) else {
                        return false;
                    };
                    island.order.0 == 0
                }) {
                    return None;
                }
            }
            MoveInOrderDirection::Forward => {
                let last_order = self.num_islands() as i32 - 1;

                if i_islands.iter().any(|i| {
                    let Some(island) = self.island_by_key(*i) else {
                        return false;
                    };
                    island.order.0 == last_order
                }) {
                    return None;
                }
            }
            _ => {}
        }

        let prev_order = self.gather_current_island_order();
        for (idx, i_island) in i_islands.iter().enumerate() {
            let Some(island) = self.island_by_key_mut(*i_island) else {
                continue;
            };

            match direction {
                MoveInOrderDirection::Forward => {
                    island.order.0 += 1;
                    island.order.1 += 1;
                }
                MoveInOrderDirection::Backward => {
                    island.order.0 -= 1;
                    island.order.1 -= 1;
                }
                MoveInOrderDirection::Start => {
                    island.order.0 = i32::MIN;
                    island.order.1 = idx as i32 + 1;
                }
                MoveInOrderDirection::End => {
                    island.order.0 = i32::MAX;
                    island.order.1 = idx as i32 + 1;
                }
            }
        }
        Some(prev_order)
    }

    pub fn restore_island_order(&mut self, prev_order: FxHashMap<FaceIndex, IslandOrder>) {
        for (i_root, order) in prev_order {
            self.island_by_face_key_mut(IslandFaceKey(i_root)).order = order;
        }
    }

    pub fn island_bounding_box_angle(
        &self,
        island: &Island,
        angle: Rad<f32>,
    ) -> (Vector2, Vector2) {
        let mx = island.matrix() * Matrix3::from(Matrix2::from_angle(angle));
        let mut vx = Vec::new();
        let _ = traverse_faces_ex(
            &self.model,
            island.root_face(),
            mx,
            NormalTraverseFace(self),
            |_, face, mx| {
                let vs = face.index_vertices().map(|v| {
                    let normal = self.model.face_plane(face);
                    mx.transform_point(Point2::from_vec(
                        normal.project(&self.model[v].pos(), self.options.scale),
                    ))
                    .to_vec()
                });
                vx.extend(vs);
                ControlFlow::Continue(())
            },
        );

        let (a, b) = util_3d::bounding_box_2d(vx);
        let m = self.options.flap_width;
        let mm = Vector2::new(m, m);
        (a - mm, b + mm)
    }
    pub fn island_best_bounding_box(&self, island: &Island) -> (Rad<f32>, (Vector2, Vector2)) {
        const TRIES: i32 = 60;

        fn bbox_weight(bb: (Vector2, Vector2)) -> f32 {
            let d = bb.1 - bb.0;
            d.y
        }

        let delta_a = Rad::full_turn() / TRIES as f32;

        let mut best_angle = Rad::zero();
        let mut best_bb = self.island_bounding_box_angle(island, best_angle);
        let mut best_width = bbox_weight(best_bb);

        let mut angle2 = delta_a;
        for _ in 1..TRIES {
            let bb2 = self.island_bounding_box_angle(island, angle2);
            let width2 = bbox_weight(bb2);

            if width2 < best_width {
                best_width = width2;
                best_angle = angle2;
                best_bb = bb2;
            }
            angle2 += delta_a;
        }
        (best_angle, best_bb)
    }
    pub fn island_by_face(&self, i_face: FaceIndex) -> IslandKey {
        // Try to use a memoized value
        let mut memo = self.memo.island_by_face.borrow_mut();
        if memo.is_empty() {
            self.rebuild_island_by_face(&mut memo);
        }
        memo[usize::from(i_face)]
    }

    pub fn island_key_by_face_key(&self, i_island_face: IslandFaceKey) -> IslandKey {
        self.island_by_face(i_island_face.0)
    }
    pub fn island_by_face_key(&self, i_island_face: IslandFaceKey) -> &Island {
        self.island_by_key(self.island_by_face(i_island_face.0))
            .unwrap()
    }
    pub fn island_by_face_key_mut(&mut self, i_island_face: IslandFaceKey) -> &mut Island {
        self.island_by_key_mut(self.island_by_face(i_island_face.0))
            .unwrap()
    }
    pub fn island_face_key_by_key(&self, i_island: IslandKey) -> Option<IslandFaceKey> {
        let island = self.island_by_key(i_island)?;
        Some(IslandFaceKey(island.root))
    }

    pub fn island_is_self_intersecting(&self, island_key: IslandKey) -> bool {
        let perimeter = self.island_perimeter(island_key);
        let mut edges: Vec<_> = perimeter.edges.iter().map(|p| (p.p0, p.p1)).collect();
        util_3d::self_instersect_polygon(&mut edges)
    }

    fn rebuild_island_by_face(&self, memo: &mut Vec<IslandKey>) {
        // This could be optimized and updated every time an island is split/joined,
        // instead of creating it from scratch every time, but is it worth it?
        memo.resize(self.model.num_faces(), IslandKey::default());
        for (i_island, island) in self.islands() {
            let _ = self.traverse_faces_no_matrix(island, |i_face| {
                memo[usize::from(i_face)] = i_island;
                ControlFlow::Continue(())
            });
        }
    }
    // Islands come and go, so this key may not exist.
    pub fn island_by_key(&self, key: IslandKey) -> Option<&Island> {
        self.islands.get(key)
    }
    pub fn island_by_key_mut(&mut self, key: IslandKey) -> Option<&mut Island> {
        self.islands.get_mut(key)
    }

    pub fn rebuild_island_names(&mut self) {
        // A, B, ... Z, AA, ... AZ, BA, .... ZZ, AAA, AAB, ...
        fn next_name(name: &mut Vec<u8>) {
            for ch in name.iter_mut().rev() {
                if *ch < b'Z' {
                    *ch += 1;
                    return;
                }
                *ch = b'A';
            }
            // The new 'A' is at the beginning, but here they are all 'A's, so it
            // doesn't matter.
            name.push(b'A');
        }

        let mut islands: Vec<_> = self.islands.values_mut().collect();
        islands.sort_by_key(|island| island.order);

        let mut island_name = Vec::new();
        // assign labels in the order islands are indexed as
        for (idx, island) in islands.into_iter().enumerate() {
            next_name(&mut island_name);
            island.name = String::from_utf8(island_name.clone()).unwrap();
            island.order = IslandOrder(idx as i32, 0);
        }
    }

    pub fn edge_status(&self, i_edge: EdgeIndex) -> EdgeStatus {
        match self.edges[usize::from(i_edge)] {
            RealEdgeStatus::Hidden => EdgeStatus::Hidden,
            RealEdgeStatus::Cut(flap_side) => EdgeStatus::Cut(flap_side),
            RealEdgeStatus::Joined => {
                if Self::should_be_soft_hidden(&self.options, &self.model[i_edge]) {
                    EdgeStatus::SoftHidden
                } else {
                    EdgeStatus::Joined
                }
            }
        }
    }
    pub fn edge_id(&self, edge: EdgeIndex) -> Option<EdgeId> {
        if self.options.edge_id_font_size <= 0.0
            || self.options.edge_id_position == EdgeIdPosition::None
        {
            return None;
        }
        self.edge_ids[usize::from(edge)]
    }

    pub fn edge_toggle_flap(
        &mut self,
        i_edge: EdgeIndex,
        action: EdgeToggleFlapAction,
    ) -> Option<FlapSide> {
        let rim = matches!(self.model()[i_edge].faces(), (_, None));
        if let RealEdgeStatus::Cut(ref mut x) = self.edges[usize::from(i_edge)] {
            Some(std::mem::replace(x, x.apply(action, rim)))
        } else {
            None
        }
    }

    pub fn edge_cut(
        &mut self,
        i_edge: EdgeIndex,
        offset: Option<f32>,
    ) -> Option<(IslandKey, IslandKey)> {
        // SoftHidden is allowed to be cut, mainly for the undo action
        match self.edges[usize::from(i_edge)] {
            RealEdgeStatus::Joined => {}
            _ => {
                return None;
            }
        }
        let edge = &self.model[i_edge];
        let (i_face_a, Some(i_face_b)) = edge.faces() else {
            return None;
        };

        //one of the edge faces will be the root of the new island, but we do not know which one, yet
        let i_island = self.island_by_face(i_face_a);

        self.edges[usize::from(i_edge)] = RealEdgeStatus::Cut(FlapSide::False);

        let mut data_found = None;
        let _ = self.traverse_faces(&self.islands[i_island], |i_face, _, fmx| {
            if i_face == i_face_a {
                data_found = Some((*fmx, i_face_b, i_face_a));
            } else if i_face == i_face_b {
                data_found = Some((*fmx, i_face_a, i_face_b));
            }
            ControlFlow::Continue(())
        });
        let (face_mx, new_root, i_face_old) = data_found.unwrap();

        let medge =
            self.face_to_face_edge_matrix(edge, &self.model[i_face_old], &self.model[new_root]);
        let mx = face_mx * medge;
        let order = self.island_by_key(i_island).unwrap().order;
        let mut new_island = Island {
            root: new_root,
            loc: Vector2::new(mx[2][0], mx[2][1]),
            rot: Rad(mx[0][1].atan2(mx[0][0])),
            mx: Matrix3::one(),
            order: IslandOrder(order.0, order.1 + 1),
            name: String::new(),
        };
        new_island.recompute_matrix();

        //Compute the offset
        if let Some(offset_on_cut) = offset {
            let sign = if edge.face_sign(new_root) { 1.0 } else { -1.0 };
            let new_root = &self.model[new_root];
            let new_root_plane = self.model.face_plane(new_root);
            let (v0, v1) = self.model.edge_pos(edge);
            let v0 = new_root_plane.project(&v0, self.options.scale);
            let v1 = new_root_plane.project(&v1, self.options.scale);
            let v0 = mx.transform_point(Point2::from_vec(v0)).to_vec();
            let v1 = mx.transform_point(Point2::from_vec(v1)).to_vec();
            let v = (v1 - v0).normalize_to(offset_on_cut);

            //priority_face makes no sense when doing a split, so pass None here unconditionally
            if self.compare_islands(&self.islands[i_island], &new_island, None) {
                let island = &mut self.islands[i_island];
                island.translate(-sign * Vector2::new(-v.y, v.x));
            } else {
                new_island.translate(sign * Vector2::new(-v.y, v.x));
            }
        }
        let i_new_island = self.islands.insert(new_island);
        self.memo.invalidate_islands(&[i_island, i_new_island]);
        Some((i_island, i_new_island))
    }

    //Retuns a map from the island that disappears into the extra join data.
    pub fn edge_join(
        &mut self,
        i_edge: EdgeIndex,
        priority_face: Option<FaceIndex>,
    ) -> Option<JoinResult> {
        match self.edges[usize::from(i_edge)] {
            RealEdgeStatus::Cut(_) => {}
            _ => {
                return None;
            }
        }
        let edge = &self.model[i_edge];
        let (i_face_a, Some(i_face_b)) = edge.faces() else {
            return None;
        };

        let i_island_b = self.island_by_face(i_face_b);
        if self.contains_face(&self.islands[i_island_b], i_face_a) {
            // Same island on both sides, nothing to do
            return None;
        }

        // Join both islands
        let i_island_a = self.island_by_face(i_face_a);
        self.memo.invalidate_islands(&[i_island_a, i_island_b]);
        let mut island_b = self.islands.remove(i_island_b).unwrap();

        // Keep position of a or b?
        if self.compare_islands(&self.islands[i_island_a], &island_b, priority_face) {
            std::mem::swap(&mut self.islands[i_island_a], &mut island_b);
        }
        self.edges[usize::from(i_edge)] = RealEdgeStatus::Joined;

        Some(JoinResult {
            i_edge,
            prev_root: island_b.root_face(),
            prev_rot: island_b.rotation(),
            prev_loc: island_b.location(),
        })
    }

    pub fn edge_undo_join(&mut self, join_result: &JoinResult) {
        self.edge_cut(join_result.i_edge, None);
        let i_prev_island = self.island_by_face(join_result.prev_root);
        let island = self.island_by_key_mut(i_prev_island).unwrap();

        island.reset_transformation(
            join_result.prev_root,
            join_result.prev_rot,
            join_result.prev_loc,
        );
    }

    fn compare_islands(&self, a: &Island, b: &Island, priority_face: Option<FaceIndex>) -> bool {
        if let Some(f) = priority_face {
            if self.contains_face(a, f) {
                return false;
            }
            if self.contains_face(b, f) {
                return true;
            }
        }
        let weight_a = self.island_face_count(a);
        let weight_b = self.island_face_count(b);
        if weight_b > weight_a {
            return true;
        }
        if weight_b < weight_a {
            return false;
        }
        usize::from(a.root) > usize::from(b.root)
    }
    pub fn contains_face(&self, island: &Island, face: FaceIndex) -> bool {
        let mut found = false;
        let _ = self.traverse_faces_no_matrix(island, |i_face| {
            if i_face == face {
                found = true;
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        });
        found
    }
    pub fn island_face_count(&self, island: &Island) -> u32 {
        let mut count = 0;
        let _ = self.traverse_faces_no_matrix(island, |_| {
            count += 1;
            ControlFlow::Continue(())
        });
        count
    }

    pub fn get_real_flat_faces(&self, i_face: FaceIndex) -> FxHashSet<FaceIndex> {
        let mut res = FxHashSet::default();
        let _ = traverse_faces_ex(
            &self.model,
            i_face,
            (),
            RealFlatTraverseFace(&self.edges),
            |i_next_face, _, _| {
                res.insert(i_next_face);
                ControlFlow::Continue(())
            },
        );
        res
    }
    pub fn get_flat_faces(&self, i_face: FaceIndex) -> FxHashSet<FaceIndex> {
        let mut res = FxHashSet::default();
        let _ = traverse_faces_ex(
            &self.model,
            i_face,
            (),
            FlatTraverseFace(self),
            |i_next_face, _, _| {
                res.insert(i_next_face);
                ControlFlow::Continue(())
            },
        );
        res
    }
    fn get_flat_faces_with_matrix(&self, i_face: FaceIndex) -> FxHashMap<FaceIndex, Matrix3> {
        let mut res = FxHashMap::default();
        let _ = traverse_faces_ex(
            &self.model,
            i_face,
            Matrix3::one(),
            FlatTraverseFaceWithMatrix(self),
            |i_next_face, _, mx| {
                res.insert(i_next_face, *mx);
                ControlFlow::Continue(())
            },
        );
        res
    }
    pub fn face_to_face_edge_matrix(&self, edge: &Edge, face_a: &Face, face_b: &Face) -> Matrix3 {
        use std::collections::hash_map::Entry::*;

        // Try to use a memoized value
        let mut memo = self.memo.face_to_face_edge_matrix.borrow_mut();

        let i_edge = self.model.edge_index(edge);
        let i_face_a = self.model.face_index(face_a);
        let i_face_b = self.model.face_index(face_b);
        match memo.entry((i_edge, i_face_a, i_face_b)) {
            Occupied(o) => *o.get(),
            Vacant(v) => {
                let value = self.face_to_face_edge_matrix_internal(edge, face_a, face_b);
                *v.insert(value)
            }
        }
    }
    fn face_to_face_edge_matrix_internal(
        &self,
        edge: &Edge,
        face_a: &Face,
        face_b: &Face,
    ) -> Matrix3 {
        let (v0, v1) = self.model.edge_pos(edge);
        let plane_a = self.model.face_plane(face_a);
        let plane_b = self.model.face_plane(face_b);
        let scale = self.options.scale;
        let a0 = plane_a.project(&v0, scale);
        let b0 = plane_b.project(&v0, scale);
        let a1 = plane_a.project(&v1, scale);
        let b1 = plane_b.project(&v1, scale);
        let mabt0 = Matrix3::from_translation(-b0);
        let mabr = Matrix3::from(Matrix2::from_angle((b1 - b0).angle(a1 - a0)));
        let mabt1 = Matrix3::from_translation(a0);
        mabt1 * mabr * mabt0
    }
    // Returns the max. angles of the flap sides, actually their cotangent, and the max. width.
    // Ideally it should return all the flap metrics
    pub fn flat_face_flap_dimensions(
        &self,
        i_face_a: FaceIndex,
        i_face_b: Option<FaceIndex>,
        i_edge: EdgeIndex,
    ) -> FlapGeom {
        use std::collections::hash_map::Entry::*;

        // Try to use a memoized value
        let mut memo = self.memo.flat_face_flap_dimensions.borrow_mut();
        let i_island = self.island_by_face(i_face_a);
        let island_data = memo.entry(i_island).or_default();
        match island_data.entry((i_face_a, i_edge)) {
            Occupied(o) => *o.get(),
            Vacant(v) => {
                let value = self.flat_face_flap_dimensions_internal(i_face_a, i_face_b, i_edge);
                *v.insert(value)
            }
        }
    }
    pub fn island_edges(&self, island: &Island) -> FxHashSet<EdgeIndex> {
        let mut res = FxHashSet::default();
        let _ = self.traverse_faces_no_matrix(island, |i_f| {
            res.extend(
                self.model[i_f]
                    .index_edges()
                    .iter()
                    .filter(|&&i| matches!(self.edge_status(i), EdgeStatus::Cut(_))),
            );
            ControlFlow::Continue(())
        });
        res
    }
    fn flat_face_flap_dimensions_internal(
        &self,
        i_face_a: FaceIndex,
        i_face_b: Option<FaceIndex>,
        i_edge: EdgeIndex,
    ) -> FlapGeom {
        // Compute the flat-face_b contour
        let scale = self.options.scale;
        let flap_angle = Rad::from(Deg(self.options.flap_angle));
        let mut a0 = flap_angle;
        let mut a1 = flap_angle;

        let SelfCollisionPerimeter {
            perimeter,
            perimeter_egde_base,
            angle_0: (angle_0, perimeter_egde_0),
            angle_1: (angle_1, perimeter_egde_1),
        } = self.self_collision_perimeter(i_edge, i_face_a);
        if perimeter.is_empty() {
            // should not happen
            return FlapGeom::default();
        }

        a0 = Rad(a0.0.min(angle_0.0));
        a1 = Rad(a1.0.min(angle_1.0));

        let base = &perimeter[perimeter_egde_base];
        let base = (base.p0, base.p1);
        let base_vec = base.1 - base.0;

        let flat_contour = if let Some(i_face_b) = i_face_b {
            let flat_face = self.get_flat_faces_with_matrix(i_face_b);

            // flat_perimeter will be the ordered perimeter of the flat extension of i_face_b, but with the coordinates contiguous to i_face_a
            let contour = self.flat_face_contour(i_face_b);
            let mut base_index = None;
            let mut flat_perimeter: Vec<FlapEdgeData> = contour
                .into_iter()
                .enumerate()
                .map(|(i, (i_e, s))| {
                    let edge = &self.model[i_e];
                    let i_face = edge.face_by_sign(s).unwrap();
                    let face = &self.model[i_face];
                    let (i_v0, i_v1) = face.vertices_of_edge(i_e).unwrap();
                    let plane = self.model.face_plane(face);
                    let mx = flat_face[&i_face];
                    let p0 = plane.project(&self.model()[i_v0].pos(), scale);
                    let p1 = plane.project(&self.model()[i_v1].pos(), scale);
                    let p0 = mx.transform_point(Point2::from_vec(p0)).to_vec();
                    let p1 = mx.transform_point(Point2::from_vec(p1)).to_vec();
                    if i_e == i_edge && i_face == i_face_b {
                        base_index = Some(i);
                    }
                    FlapEdgeData {
                        i_edge: i_e,
                        face_sign: s,
                        p0,
                        p1,
                    }
                })
                .collect();

            let base_index = base_index.unwrap();
            let d0 =
                &flat_perimeter[(base_index + flat_perimeter.len() - 1) % flat_perimeter.len()];
            let d1 = &flat_perimeter[(base_index + 1) % flat_perimeter.len()];

            // ** Compute max flap angles **
            {
                let e0 = d0.p1 - d0.p0;
                let e1 = d1.p0 - d0.p1;
                let e2 = d1.p1 - d1.p0;
                let angle_0 = Rad::turn_div_2() - e1.angle(e0);
                let angle_1 = Rad::turn_div_2() - e2.angle(e1);

                a0 = Rad(a0.0.min(angle_0.0));
                a1 = Rad(a1.0.min(angle_1.0));
            }

            // Convert the flat_contour to island coordinates, we know that this edge should match, inverted
            let mx = Matrix3::from_translation(base.0)
                * Matrix3::from_angle_z((d0.p1 - d1.p0).angle(base_vec))
                * Matrix3::from_translation(-d1.p0);

            for edata in &mut flat_perimeter {
                edata.p0 = mx.transform_point(Point2::from_vec(edata.p0)).to_vec();
                edata.p1 = mx.transform_point(Point2::from_vec(edata.p1)).to_vec();
            }

            Some((flat_perimeter, base_index))
        } else {
            // It is a rim edge, no corresponding flat face
            None
        };

        // ** Compute max flap width **
        //
        // Maximum width is computed with a flap angle of 90°, that is not exact, but the difference
        // should be quite small and always to the safe side.
        // We look in the flat_contour of the face B for the nearest point to the selected edge, that falls inside
        // an imaginary flap of 90° angle and infinite width.
        // This nearest point must be either a vertex or the intersection of an edge with the sides of the flap.

        // Normalize the perpendicular to make easier to compute the distance later, then it is just the offset returned by util_3d.
        let n = Vector2::new(-base_vec.y, base_vec.x).normalize();
        let base_len = base_vec.magnitude();

        // (a0,a1) are the biggest angles that fit, and usually smaller angles will result in
        // smaller width too, but in some edge cases a smaller angle will result in a larger width,
        // and the user will probably prefer the biggest flap area, so we try with some extra angles and see
        // what happens

        let compute_width = |a0: Rad<f32>, a1: Rad<f32>| -> f32 {
            let mut minimum_width = self.options.flap_width;
            let (flap_sin_0, flap_cos_0) = a0.sin_cos();
            let normal_0 = Vector2::new(
                n.x * flap_sin_0 - n.y * flap_cos_0,
                n.x * flap_cos_0 + n.y * flap_sin_0,
            );
            //90° is the original normal so switch the sin/cos in these rotations
            let (flap_sin_1, flap_cos_1) = a1.sin_cos();
            let normal_1 = Vector2::new(
                n.x * flap_sin_1 + n.y * flap_cos_1,
                -n.x * flap_cos_1 + n.y * flap_sin_1,
            );

            // base is inverted here, because the flap goes to the outside, so side_0 is in the second base point, side_1 is in the first one.
            let side_0 = (base.1, base.1 + normal_0);
            let side_1 = (base.0, base.0 + normal_1);

            // Collisions are checked with a [0..1] f32 interval, but we extend it by a little bit to
            // make for precision losses.
            // Ideally, we would want to make the (0..1) range a bit longer if the angle of `other` to the next edge
            // is >180° and shorter if the angle is <180°, but doesn't seem to be worth it. Making it always a bit longer
            // works for a more conservative solution.
            const EPSILON: f32 = 1e-4;
            const ZERO: f32 = -EPSILON;
            const ONE: f32 = 1.0 + EPSILON;

            // Compute the lines that will limit this flap
            let from_flat_contour = flat_contour.iter().flat_map(|(flat_contour, base_index)| {
                flat_contour
                    .iter()
                    .enumerate()
                    .filter_map(|(index, other)| {
                        // The selected edge and its adjacent edges don't need to be considered, because we adjust the angle of the real
                        // flap to avoid crossing those.
                        let prev = (*base_index + flat_contour.len() - 1) % flat_contour.len();
                        let next = (*base_index + 1) % flat_contour.len();
                        if index == *base_index || index == prev || index == next {
                            return None;
                        }
                        let next_2 = (*base_index + 2) % flat_contour.len();
                        Some((other, index != next_2))
                    })
            });

            let from_perimeter = perimeter.iter().enumerate().filter_map(|(i_other, other)| {
                if i_other == perimeter_egde_0
                    || i_other == perimeter_egde_base
                    || i_other == perimeter_egde_1
                {
                    return None;
                }
                let check_base = perimeter_egde_1 != usize::MAX
                    && other.p0.distance2(perimeter[perimeter_egde_1].p1) > 1e-4;
                Some((other, check_base))
            });

            for (other, check_base) in from_flat_contour.chain(from_perimeter) {
                // Check the intersections with the edges of the imaginary flap:
                for (flap_sin, side) in [(flap_sin_0, side_0), (flap_sin_1, side_1)] {
                    let (_, o1, o2) = util_3d::line_line_intersection((other.p0, other.p1), side);
                    if (ZERO..=ONE).contains(&o1) && ZERO <= o2 {
                        minimum_width = minimum_width.min(o2 * flap_sin);
                    }
                }

                // Check the vertices of the other edge.
                // We can skip the vertices shared with the adjacent edges to the base
                // And since the contour is contiguous every point appears twice, one as p0 and another as p1,
                // so we can check just one of them per edge
                if check_base
                    && util_3d::point_line_side(other.p0, side_0)
                    && !util_3d::point_line_side(other.p0, side_1)
                    && util_3d::point_line_side(other.p0, base)
                {
                    let (_seg_0_off, seg_0_dist) = util_3d::point_line_distance(other.p0, base);
                    minimum_width = minimum_width.min(seg_0_dist);
                }
            }
            minimum_width
        };
        let flap_area = |a0: Rad<f32>, a1: Rad<f32>, width: f32| -> f32 {
            if a0.0 <= 0.0 || a1.0 <= 0.0 {
                return 0.0;
            }
            let tan_0 = a0.cot();
            let tan_1 = a1.cot();
            let base2 = base_len - (tan_0 + tan_1) * width;
            if base2 > 0.0 {
                // trapezium
                width * (base_len + base2) / 2.0
            } else {
                // triangle
                let tri_width = base_len / (tan_0 + tan_1);
                tri_width * base_len / 2.0
            }
        };

        let mut width = compute_width(a0, a1);
        let mut area = flap_area(a0, a1, width);
        let (mut doing0, mut doing1) = (true, true);
        let step = Rad::from(Deg(5.0));
        while doing0 || doing1 {
            if doing0 {
                let a0x = a0 - step;
                if a0x > Rad(0.0) {
                    let w = compute_width(a0x, a1);
                    let a = flap_area(a0x, a1, w);
                    if a > area {
                        width = w;
                        area = a;
                        a0 = a0x;
                        doing1 = true;
                    } else {
                        doing0 = false;
                    }
                } else {
                    doing0 = false;
                }
            }
            if doing1 {
                let a1x = a1 - step;
                if a1x > Rad(0.0) {
                    let w = compute_width(a0, a1x);
                    let a = flap_area(a0, a1x, w);
                    if a > area {
                        width = w;
                        area = a;
                        a1 = a1x;
                        doing0 = true;
                    } else {
                        doing1 = false;
                    }
                } else {
                    doing1 = false;
                }
            }
        }
        if a0.0 <= 0.0 || a1.0 <= 0.0 {
            // Invalid flap
            FlapGeom::default()
        } else {
            let tan_0 = a0.cot();
            let tan_1 = a1.cot();
            let base2 = base_len - (tan_0 + tan_1) * width;
            let triangular = base2 <= 0.0;
            if triangular {
                width = base_len / (tan_0 + tan_1);
            }
            FlapGeom {
                tan_0,
                tan_1,
                width,
                triangular,
            }
        }
    }

    pub fn traverse_faces<F>(&self, island: &Island, visit_face: F) -> ControlFlow<()>
    where
        F: FnMut(FaceIndex, &Face, &Matrix3) -> ControlFlow<()>,
    {
        traverse_faces_ex(
            &self.model,
            island.root_face(),
            island.matrix(),
            NormalTraverseFace(self),
            visit_face,
        )
    }
    pub fn traverse_faces_no_matrix<F>(&self, island: &Island, mut visit_face: F) -> ControlFlow<()>
    where
        F: FnMut(FaceIndex) -> ControlFlow<()>,
    {
        traverse_faces_ex(
            &self.model,
            island.root_face(),
            (),
            NoMatrixTraverseIsland(&self.edges),
            |i, _, ()| visit_face(i),
        )
    }
    pub fn try_join_strip(&mut self, i_edge: EdgeIndex) -> Vec<JoinResult> {
        let mut join_res = Vec::default();
        let mut i_edges = vec![i_edge];
        while let Some(i_edge) = i_edges.pop() {
            // First try to join the edge, if it fails skip.
            let (i_face_a, Some(i_face_b)) = self.model[i_edge].faces() else {
                continue;
            };
            // Only cuts can be joined
            if !matches!(self.edge_status(i_edge), EdgeStatus::Cut(_)) {
                continue;
            }

            // Compute the number of faces before joining them, a strip is made of quads,
            // and each square has 2 triangles. At least one of them must be a quad.
            let n_faces_a =
                self.island_face_count(self.island_by_key(self.island_by_face(i_face_a)).unwrap());
            let n_faces_b =
                self.island_face_count(self.island_by_key(self.island_by_face(i_face_b)).unwrap());
            if n_faces_a != 2 && n_faces_b != 2 {
                continue;
            }

            let r = self.edge_join(i_edge, None);
            // Join failed?
            let Some(r) = r else { continue };
            join_res.push(r);

            // Move to the opposite edge of both faces
            for (i_face, n_faces) in [(i_face_a, n_faces_a), (i_face_b, n_faces_b)] {
                // face strips must be made by isolated quads: 4 flat edges and 2 faces
                let edges: Vec<_> = self
                    .get_flat_faces(i_face)
                    .into_iter()
                    .flat_map(|f| self.model[f].vertices_with_edges())
                    .filter(|(_, _, e)| !self.edge_status(*e).is_hidden())
                    .collect();

                if n_faces != 2 {
                    continue;
                }
                if edges.len() != 4 {
                    continue;
                }
                let Some(&(this_v0, this_v1, _)) = edges.iter().find(|(_, _, i_e)| *i_e == i_edge)
                else {
                    continue;
                };
                // Get the opposite edge, if any
                let Some(&(_, _, opposite)) = edges.iter().find(|&&(i_v0, i_v1, i_e)| {
                    if i_e == i_edge {
                        return false;
                    }
                    if i_v0 == this_v0 || i_v0 == this_v1 || i_v1 == this_v0 || i_v1 == this_v1 {
                        return false;
                    }
                    true
                }) else {
                    continue;
                };
                i_edges.push(opposite);
            }
        }
        join_res
    }

    pub fn auto_join_edges(&mut self, mut i_island: IslandKey) -> Vec<JoinResult> {
        let mut res = Vec::new();

        let Some(island) = self.island_by_key(i_island) else {
            return res;
        };

        // Get all the island edges that can be joined.
        let mut edges = self
            .island_edges(island)
            .into_iter()
            .filter_map(|i_edge| {
                let edge = &self.model[i_edge];
                let (fa, fb) = edge.faces();
                // Discard rims
                let fb = fb?;
                let soft_hidden = Self::should_be_soft_hidden(&self.options, &self.model[i_edge]);
                Some((i_edge, fa, fb, soft_hidden))
            })
            .collect::<Vec<_>>();

        // Sort from best to worst.
        // And edge is best when it links to a small island, because we don't like small islands.
        // Even better if the edge has a small angle.
        edges.sort_by_cached_key(|&(_, fa, fb, soft_hidden)| {
            let ia = self.island_by_face(fa);
            let ib = self.island_by_face(fb);
            let i_other_island = if i_island == ia {
                ib
            } else if i_island == ib {
                ia
            } else {
                return (true, u32::MAX);
            };
            let island = self.island_by_key(i_other_island).unwrap();
            let face_count = self.island_face_count(island);
            (!soft_hidden, face_count)
        });

        // Islands come and go, use the key to identify
        // We must recompute `i_island`` for every cut/join
        let i_face_root = island.root;

        let mut some_soft_hidden_joined = false;

        for (i_edge, fa, fb, soft_hidden) in edges {
            // Check the own side of the edge, to keep the transformation of the island.
            let this_face = if self.island_by_face(fa) == i_island {
                Some(fa)
            } else if self.island_by_face(fb) == i_island {
                Some(fb)
            } else {
                // Should not happend
                continue;
            };

            if !soft_hidden && some_soft_hidden_joined {
                // If any soft-hidden edge has been joined, do not join any non soft-hidden.
                // The use can click again if they wish.
                break;
            }

            // Try to join the edge
            let join_res = self.edge_join(i_edge, this_face);
            // If the join failed, skip
            let Some(join_res) = join_res else { continue };

            //Recompute `i_island`
            i_island = self.island_by_face(i_face_root);

            // If the resulting island is self-intersecting, rollback
            if self.island_is_self_intersecting(i_island) {
                self.edge_undo_join(&join_res);

                //Recompute `i_island` again
                i_island = self.island_by_face(i_face_root);
                continue;
            }

            // Success!
            res.push(join_res);
            if soft_hidden {
                some_soft_hidden_joined = true;
            }
        }

        res
    }

    pub fn pack_islands(&mut self) -> u32 {
        self.pack_islands_sorted(false)
    }

    pub fn pack_islands_sorted(&mut self, alphabetically: bool) -> u32 {
        let mut row_height = 0.0f32;
        let mut pos_x = 0.0;
        let mut pos_y = 0.0;
        let mut num_in_row = 0;

        let mut page = 0;
        let page_margin = Vector2::new(self.options.margin.1, self.options.margin.0);
        let page_size = Vector2::new(
            self.options.page_size.0 - self.options.margin.1 - self.options.margin.2,
            self.options.page_size.1 - self.options.margin.0 - self.options.margin.3,
        );
        let mut zero = self.options().page_position(page) + page_margin;

        // The island position cannot be updated while iterating
        let mut positions = slotmap::SecondaryMap::<IslandKey, (Rad<f32>, Vector2)>::new();

        let mut ordered_islands: Vec<_> = self
            .islands
            .iter()
            .map(|(i_island, island)| {
                let (angle, bbox) = self.island_best_bounding_box(island);
                (i_island, angle, bbox)
            })
            .collect();

        if alphabetically {
            ordered_islands.sort_by_key(|(key, _, _)| self.islands[*key].order);
        } else {
            ordered_islands.sort_by_key(|(_, _, bbox)| {
                let w = bbox.1.x - bbox.0.x;
                let h = bbox.1.y - bbox.0.y;
                -(w * h) as i64
            });
        }
        for (i_island, angle, bbox) in ordered_islands {
            let mut next_pos_x = pos_x + bbox.1.x - bbox.0.x;
            if next_pos_x > page_size.x && num_in_row > 0 {
                next_pos_x -= pos_x;
                pos_x = 0.0;
                pos_y += row_height;
                row_height = 0.0;
                num_in_row = 0;
                if pos_y > page_size.y {
                    pos_y = 0.0;
                    page += 1;
                    zero = self.options().page_position(page) + page_margin;
                }
            }
            let pos = Vector2::new(pos_x - bbox.0.x, pos_y - bbox.0.y);
            pos_x = next_pos_x;
            row_height = row_height.max(bbox.1.y - bbox.0.y);
            num_in_row += 1;

            positions.insert(i_island, (angle, zero + pos));
        }
        for (i_island, (angle, pos)) in positions {
            let island = self.island_by_key_mut(i_island).unwrap();
            island.loc += pos;
            island.rot += angle;
            island.recompute_matrix();
        }
        page + 1
    }

    // Returns the island perimeter in paper size, but, beware! with an arbitrary position
    pub fn island_perimeter(&self, island_key: IslandKey) -> Perimeter {
        use std::collections::hash_map::Entry::*;

        let mut memo = self.memo.island_perimeters.borrow_mut();
        match memo.entry(island_key) {
            Occupied(o) => {
                let peri = o.get();
                peri.clone()
            }
            Vacant(v) => {
                let peri = self.island_perimeter_internal(island_key);
                let peri = v.insert(peri);
                peri.clone()
            }
        }
    }

    pub fn island_polylabel(&self, island_key: IslandKey) -> Vector2 {
        let peri = self.island_perimeter(island_key);
        let polylabel = match peri.polylabel.get() {
            Some(pl) => pl,
            None => {
                // This is computed lazily
                let (best_pl, best_dist) = self.island_polylabel_internal(island_key);
                let pl = if best_dist > 2.0 * self.options.edge_id_font_size * 25.4 / 72.0 {
                    best_pl
                } else {
                    let points: Vec<Vector2> = peri.edges.iter().map(|e| e.p0).collect();
                    let (island_pl, _island_dist) = util_3d::polylabel_simple(&points, 0.1);
                    island_pl
                };
                peri.polylabel.set(Some(pl));
                pl
            }
        };

        let m2 = self.island_by_key(island_key).unwrap().matrix();
        let m = m2 * peri.mx_inv;

        m.transform_point(Point2::from_vec(polylabel)).to_vec()
    }

    fn island_polylabel_internal(&self, island_key: IslandKey) -> (Vector2, f32) {
        let island = self.island_by_key(island_key).unwrap();
        let mut best = None;
        let mut visited = FxHashSet::default();
        let _ = self.traverse_faces(island, |i_face, _, mx| {
            if !visited.insert(i_face) {
                return ControlFlow::Continue(());
            }

            let (verts, faces) = self.polygon_verts_for_flat_face(i_face);
            visited.extend(faces.keys());

            let (point, distance) = util_3d::polylabel_simple(&verts, 0.1);
            let point = mx.transform_point(Point2::from_vec(point)).to_vec();
            if best
                .as_ref()
                .is_none_or(|(_, best_distance)| distance > *best_distance)
            {
                best = Some((point, distance));
            }

            ControlFlow::Continue(())
        });
        best.unwrap()
    }

    // Returns the perimeter of a flat-face and the set of FaceIndex that compose it
    fn polygon_verts_for_flat_face(
        &self,
        i_face: FaceIndex,
    ) -> (Vec<Vector2>, FxHashMap<FaceIndex, Matrix3>) {
        let flat_face = self.get_flat_faces_with_matrix(i_face);
        let scale = self.options.scale;
        let points = self
            .flat_face_contour(i_face)
            .into_iter()
            .map(|(i_edge, face_sign)| {
                let edge = &self.model[i_edge];
                let i_face = edge.face_by_sign(face_sign).unwrap();
                let face = &self.model[i_face];
                let (i_v0, _) = face.vertices_of_edge(i_edge).unwrap();
                let plane = self.model.face_plane(face);
                let v = &self.model[i_v0];
                let p = plane.project(&v.pos(), scale);
                flat_face[&i_face]
                    .transform_point(Point2::from_vec(p))
                    .to_vec()
            })
            .collect();
        (points, flat_face)
    }

    pub fn matching_edges(&self, island_key: IslandKey) -> Rc<[EdgeIndex]> {
        use std::collections::hash_map::Entry::*;

        let mut memo = self.memo.matching_edges.borrow_mut();
        match memo.entry(island_key) {
            Occupied(o) => {
                let edges = o.get();
                Rc::clone(edges)
            }
            Vacant(v) => {
                let edges = self.matching_edges_internal(island_key);
                let edges = v.insert(edges);
                Rc::clone(edges)
            }
        }
    }

    fn island_perimeter_internal(&self, island_key: IslandKey) -> Perimeter {
        let island = self.island_by_key(island_key).unwrap();
        let scale = self.options.scale;

        let mut mxs = FxHashMap::default();
        let _ = self.traverse_faces(island, |i_face, _, mx| {
            mxs.insert(i_face, *mx);
            ControlFlow::Continue(())
        });

        let edges: Rc<[FlapEdgeData]> = self
            .island_contour(island_key)
            .into_iter()
            .map(|(i_edge, face_sign)| {
                let edge = &self.model[i_edge];
                let i_face = edge.face_by_sign(face_sign).unwrap();
                let face = &self.model[i_face];
                let (i_v0, i_v1) = face.vertices_of_edge(i_edge).unwrap();
                let plane = self.model.face_plane(face);
                let mx = &mxs[&i_face];
                let tr = |v: VertexIndex| {
                    let v = &self.model[v];
                    let v = plane.project(&v.pos(), scale);
                    mx.transform_point(Point2::from_vec(v)).to_vec()
                };
                FlapEdgeData {
                    i_edge,
                    face_sign,
                    p0: tr(i_v0),
                    p1: tr(i_v1),
                }
            })
            .collect();

        Perimeter {
            mx_inv: island.matrix().invert().unwrap_or(Matrix3::identity()),
            edges,
            polylabel: Rc::new(std::cell::Cell::new(None)),
        }
    }

    fn matching_edges_internal(&self, island_key: IslandKey) -> Rc<[EdgeIndex]> {
        let perimeter = self.island_perimeter(island_key);

        // Find matching edges in the perimeter.
        // A matching edge is a cut edge that has both faces in the same island, and that when projected
        // to the paper, both edges are almost overlapping.
        // Currently the threshold for matching edges is hardcoded to 1mm.
        perimeter
            .edges
            .iter()
            .filter_map(|d| {
                if d.face_sign {
                    return None;
                }
                let d2 = perimeter
                    .edges
                    .iter()
                    .find(|d2| d2.i_edge == d.i_edge && d2.face_sign)?;

                let (s1, s2) = d.diff2(d2);
                let s = s1.max(s2);
                if s >= 1.0 * 1.0 {
                    return None;
                }
                Some(d.i_edge)
            })
            .collect()
    }

    // Given an edge, compute the island perimeter, and the angles that it forms with its adjacent edges
    fn self_collision_perimeter(
        &self,
        i_edge: EdgeIndex,
        i_face_a: FaceIndex,
    ) -> SelfCollisionPerimeter {
        let island_key = self.island_by_face(i_face_a);
        let perimeter = self.island_perimeter(island_key);
        let edge = &self.model[i_edge];
        let face_sign = edge.face_sign(i_face_a);
        let base_on_paper = perimeter
            .edges
            .iter()
            .position(|e| i_edge == e.i_edge && face_sign == e.face_sign);

        let Some(perimeter_egde_base) = base_on_paper else {
            // should not happen
            return SelfCollisionPerimeter::default();
        };

        let base = &perimeter.edges[perimeter_egde_base];
        let base = (base.p0, base.p1);

        // Get the order of the contour edges
        let Some(base_pos) = perimeter
            .edges
            .iter()
            .position(|flap| flap.i_edge == i_edge && flap.face_sign == edge.face_sign(i_face_a))
        else {
            // should not happen
            return SelfCollisionPerimeter::default();
        };
        let prev_index = (base_pos + perimeter.edges.len() - 1) % perimeter.edges.len();
        let next_index = (base_pos + 1) % perimeter.edges.len();
        let prev_flap = &perimeter.edges[prev_index];
        let next_flap = &perimeter.edges[next_index];

        let angle_0 = Rad::turn_div_2() - (base.1 - base.0).angle(next_flap.p1 - next_flap.p0);
        let angle_1 = Rad::turn_div_2() - (prev_flap.p1 - prev_flap.p0).angle(base.1 - base.0);

        SelfCollisionPerimeter {
            perimeter: perimeter.edges,
            perimeter_egde_base,
            angle_0: (angle_0, next_index),
            angle_1: (angle_1, prev_index),
        }
    }

    fn island_contour(&self, i_island: IslandKey) -> OrderedContour {
        let island = self.island_by_key(i_island).unwrap();
        let mut first = None;
        let _ = traverse_faces_ex(
            &self.model,
            island.root_face(),
            (),
            NoMatrixTraverseIsland(&self.edges),
            |i_face, face, _| {
                for i_edge in face.index_edges() {
                    if let EdgeStatus::Cut(_) = self.edge_status(i_edge) {
                        first = Some((i_edge, i_face));
                        return ControlFlow::Break(());
                    }
                }
                ControlFlow::Continue(())
            },
        );

        let Some((i_edge, i_face)) = first else {
            return OrderedContour::default();
        };
        self.extend_contour(i_face, i_edge, |i_e| {
            matches!(self.edge_status(i_e), EdgeStatus::Cut(_))
        })
    }

    pub fn flat_face_contour(&self, i_face: FaceIndex) -> OrderedContour {
        let face = &self.model[i_face];
        let first = face
            .index_edges()
            .into_iter()
            .find(|&i_e| !self.edge_status(i_e).is_hidden());

        let Some(i_edge) = first else {
            return OrderedContour::default();
        };
        self.extend_contour(i_face, i_edge, |i_e| !self.edge_status(i_e).is_hidden())
    }

    fn extend_contour(
        &self,
        mut i_face: FaceIndex,
        mut i_edge: EdgeIndex,
        is_contour: impl Fn(EdgeIndex) -> bool,
    ) -> OrderedContour {
        let mut contour = Vec::new();
        let first_edge = (i_edge, self.model[i_edge].face_sign(i_face));
        loop {
            let face = &self.model[i_face];
            let (i_edge_next, _) = face.next_edge(i_edge);
            i_edge = i_edge_next;
            let edge = &self.model[i_edge];
            if is_contour(i_edge) {
                let next_edge = (i_edge, edge.face_sign(i_face));
                contour.push((next_edge.0, next_edge.1));
                if next_edge == first_edge {
                    break;
                }
            } else {
                let faces = edge.faces();
                i_face = match faces {
                    (fa, Some(fb)) if fa == i_face => fb,
                    (fa, Some(fb)) if fb == i_face => fa,
                    _ => {
                        // Should not happen!
                        log::error!("Broken contour!");
                        break;
                    }
                };
            }
        }
        contour
    }
}

struct SelfCollisionPerimeter {
    perimeter: Rc<[FlapEdgeData]>,
    perimeter_egde_base: usize,
    angle_0: (Rad<f32>, usize),
    angle_1: (Rad<f32>, usize),
}

impl Default for SelfCollisionPerimeter {
    fn default() -> Self {
        SelfCollisionPerimeter {
            perimeter: Vec::new().into(),
            perimeter_egde_base: usize::MAX,
            angle_0: (Rad::turn_div_2(), usize::MAX),
            angle_1: (Rad::turn_div_2(), usize::MAX),
        }
    }
}

pub fn traverse_faces_ex<F, TP>(
    model: &Model,
    root: FaceIndex,
    initial_state: TP::State,
    mut policy: TP,
    mut visit_face: F,
) -> ControlFlow<()>
where
    F: FnMut(FaceIndex, &Face, &TP::State) -> ControlFlow<()>,
    TP: TraverseFacePolicy,
{
    let mut visited_faces = FxHashSet::default();
    let mut stack = vec![(root, root, initial_state)];
    visited_faces.insert(root);

    while let Some((i_parent, i_face, m)) = stack.pop() {
        let face = &model[i_face];
        visit_face(i_face, face, &m)?;
        for i_edge in face.index_edges() {
            if !policy.cross_edge(i_edge) {
                continue;
            }
            let edge = &model[i_edge];
            let (fa, fb) = edge.faces();
            for i_next_face in std::iter::once(fa).chain(fb) {
                if i_next_face == i_parent || i_next_face == i_face {
                    continue;
                }
                if visited_faces.insert(i_next_face) {
                    let next_state = policy.next_state(&m, edge, face, i_next_face);
                    stack.push((i_face, i_next_face, next_state));
                } else {
                    policy.duplicated_face(i_face, i_edge, i_next_face);
                }
            }
        }
    }
    ControlFlow::Continue(())
}

pub trait TraverseFacePolicy {
    type State: Copy;
    fn cross_edge(&self, i_edge: EdgeIndex) -> bool;
    fn duplicated_face(&mut self, _i_face: FaceIndex, _i_edge: EdgeIndex, _i_next_face: FaceIndex) {
    }
    fn next_state(
        &self,
        st: &Self::State,
        _edge: &Edge,
        _face: &Face,
        _i_next_face: FaceIndex,
    ) -> Self::State {
        *st
    }
}

struct NormalTraverseFace<'a>(&'a Papercraft);

impl TraverseFacePolicy for NormalTraverseFace<'_> {
    type State = Matrix3;

    fn cross_edge(&self, i_edge: EdgeIndex) -> bool {
        match self.0.edges[usize::from(i_edge)] {
            RealEdgeStatus::Cut(_) => false,
            RealEdgeStatus::Joined | RealEdgeStatus::Hidden => true,
        }
    }
    fn next_state(
        &self,
        st: &Self::State,
        edge: &Edge,
        face: &Face,
        i_next_face: FaceIndex,
    ) -> Self::State {
        let next_face = &self.0.model[i_next_face];
        let medge = self.0.face_to_face_edge_matrix(edge, face, next_face);
        st * medge
    }
}

struct NoMatrixTraverseIsland<'a>(&'a [RealEdgeStatus]);

impl TraverseFacePolicy for NoMatrixTraverseIsland<'_> {
    type State = ();

    fn cross_edge(&self, i_edge: EdgeIndex) -> bool {
        match self.0[usize::from(i_edge)] {
            RealEdgeStatus::Cut(_) => false,
            RealEdgeStatus::Joined | RealEdgeStatus::Hidden => true,
        }
    }
}

struct RealFlatTraverseFace<'a>(&'a [RealEdgeStatus]);

impl TraverseFacePolicy for RealFlatTraverseFace<'_> {
    type State = ();

    fn cross_edge(&self, i_edge: EdgeIndex) -> bool {
        match self.0[usize::from(i_edge)] {
            RealEdgeStatus::Hidden => true,
            RealEdgeStatus::Joined | RealEdgeStatus::Cut(_) => false,
        }
    }
}

struct FlatTraverseFace<'a>(&'a Papercraft);

impl TraverseFacePolicy for FlatTraverseFace<'_> {
    type State = ();

    fn cross_edge(&self, i_edge: EdgeIndex) -> bool {
        self.0.edge_status(i_edge).is_hidden()
    }
}

struct FlatTraverseFaceWithMatrix<'a>(&'a Papercraft);

impl TraverseFacePolicy for FlatTraverseFaceWithMatrix<'_> {
    type State = Matrix3;

    fn cross_edge(&self, i_edge: EdgeIndex) -> bool {
        self.0.edge_status(i_edge).is_hidden()
    }

    fn next_state(
        &self,
        st: &Self::State,
        edge: &Edge,
        face: &Face,
        i_next_face: FaceIndex,
    ) -> Self::State {
        let next_face = &self.0.model[i_next_face];
        let medge = self.0.face_to_face_edge_matrix(edge, face, next_face);
        st * medge
    }
}

pub struct BodyTraverse;

impl TraverseFacePolicy for BodyTraverse {
    type State = ();

    fn cross_edge(&self, _i_edge: EdgeIndex) -> bool {
        true
    }
}

// Intead of a plain number, use a pair to be able to put a value in between two consecutive numbers.
#[derive(Debug, Copy, Clone, PartialOrd, Ord, PartialEq, Eq)]
pub struct IslandOrder(pub i32, pub i32);

#[derive(Debug)]
pub struct Island {
    root: FaceIndex,

    rot: Rad<f32>,
    loc: Vector2,
    mx: Matrix3,
    order: IslandOrder,
    name: String,
}

impl ser::slot_map::SlotMapKeyOrder for Island {
    type OrderKey = IslandOrder;

    fn slot_map_key_order(&self) -> Self::OrderKey {
        self.order
    }

    fn slot_map_set_key_index(&mut self, index: usize) {
        self.order = IslandOrder(index as i32, 0);
    }
}

impl Island {
    pub fn root_face(&self) -> FaceIndex {
        self.root
    }
    pub fn rotation(&self) -> Rad<f32> {
        self.rot
    }
    pub fn location(&self) -> Vector2 {
        self.loc
    }
    pub fn matrix(&self) -> Matrix3 {
        self.mx
    }
    pub fn reset_transformation(&mut self, root_face: FaceIndex, rot: Rad<f32>, loc: Vector2) {
        //WARNING: root_face should be already of this island
        self.root = root_face;
        self.rot = rot;
        self.loc = loc;
        self.recompute_matrix();
    }
    pub fn translate(&mut self, delta: Vector2) {
        self.loc += delta;
        self.recompute_matrix();
    }
    pub fn rotate(&mut self, angle: impl Into<Rad<f32>>, center: Vector2) {
        let angle = angle.into();
        self.rot = (self.rot + angle).normalize();
        self.loc = center + Matrix2::from_angle(angle) * (self.loc - center);

        self.recompute_matrix();
    }
    fn recompute_matrix(&mut self) {
        let r = Matrix3::from(cgmath::Matrix2::from_angle(self.rot));
        let t = Matrix3::from_translation(self.loc);
        self.mx = t * r;
    }
    pub fn name(&self) -> &str {
        &self.name
    }
}

/// This macro implements Serialize and Deserialize for an enum as integers,
/// eensuring that all the same values are used for both.
macro_rules! ser_de_for_enum_as_i32 {
    ($name:ident $error:literal { $($vals:tt)* } ) => {
        impl Serialize for $name {
            fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
            where
                S: serde::Serializer,
            {
                let is = ser_de_for_enum_as_i32! { @SER self, $($vals)* };
                serializer.serialize_i32(is)
            }
        }
        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
            where
                D: serde::Deserializer<'de>,
            {
                let d = i32::deserialize(deserializer)?;
                let res = ser_de_for_enum_as_i32! { @DE d, $error, $($vals)* };
                Ok(res)
            }
        }
    };
    // We need two nested expansions because the same tokens are to be interpretd as patterns or as values, depending on the function.
    ( @SER $x:expr , $( $key:pat => $val:expr , )* ) => {
        match $x {
            $(
                $key => $val,
            )*
        }
    };
    // Note that for DE key and val are switched
    ( @DE $x:expr , $err:expr , $( $key:expr => $val:pat , )* ) => {
        match $x {
            $(
                $val => $key,
            )*
            _ => return Err(serde::de::Error::missing_field($err)),
        }
    };
}

ser_de_for_enum_as_i32! {
    RealEdgeStatus "invalid edge status" {
        RealEdgeStatus::Hidden => 0,
        RealEdgeStatus::Joined => 1,
        RealEdgeStatus::Cut(FlapSide::False) => 2,
        RealEdgeStatus::Cut(FlapSide::True) => 3,
        RealEdgeStatus::Cut(FlapSide::Hidden) => 4,
    }
}

ser_de_for_enum_as_i32! {
    FlapStyle "invalid tab_style value" {
        FlapStyle::Textured => 0,
        FlapStyle::HalfTextured => 1,
        FlapStyle::White => 2,
        FlapStyle::None => 3,
    }
}

ser_de_for_enum_as_i32! {
    FoldStyle "invalid fold_style value" {
        FoldStyle::Full => 0,
        FoldStyle::FullAndOut => 1,
        FoldStyle::Out => 2,
        FoldStyle::In => 3,
        FoldStyle::InAndOut => 4,
        FoldStyle::None => 5,
    }
}

ser_de_for_enum_as_i32! {
    EdgeIdPosition "invalid edge_id_position value" {
        EdgeIdPosition::None => 0,
        EdgeIdPosition::Outside => 1,
        EdgeIdPosition::Inside => -1,
    }
}

impl Serialize for Island {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        let mut map = serializer.serialize_struct("Island", 4)?;
        map.serialize_field("root", &usize::from(self.root))?;
        map.serialize_field("x", &self.loc.x)?;
        map.serialize_field("y", &self.loc.y)?;
        map.serialize_field("r", &self.rot.0)?;
        map.end()
    }
}

impl<'de> Deserialize<'de> for Island {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct Def {
            root: usize,
            x: f32,
            y: f32,
            r: f32,
        }
        let d = Def::deserialize(deserializer)?;
        let mut island = Island {
            root: FaceIndex::from(d.root),
            loc: Vector2::new(d.x, d.y),
            rot: Rad(d.r),
            mx: Matrix3::one(),
            order: IslandOrder(0, 0),
            name: String::new(),
        };
        island.recompute_matrix();
        Ok(island)
    }
}

impl Serialize for LineConfig {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        let mut map = serializer.serialize_struct("line", 4)?;
        map.serialize_field("thick", &self.thick)?;
        map.serialize_field("r", &self.color.r)?;
        map.serialize_field("g", &self.color.g)?;
        map.serialize_field("b", &self.color.b)?;
        map.serialize_field("a", &self.color.a)?;
        map.end()
    }
}

impl<'de> Deserialize<'de> for LineConfig {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct Def {
            thick: f32,
            r: f32,
            g: f32,
            b: f32,
            a: f32,
        }
        let d = Def::deserialize(deserializer)?;
        Ok(LineConfig {
            thick: d.thick,
            color: Color::new(d.r, d.g, d.b, d.a),
        })
    }
}

impl Serialize for MyColor {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        let mut map = serializer.serialize_struct("color", 4)?;
        map.serialize_field("r", &self.0.r)?;
        map.serialize_field("g", &self.0.g)?;
        map.serialize_field("b", &self.0.b)?;
        map.serialize_field("a", &self.0.a)?;
        map.end()
    }
}

impl<'de> Deserialize<'de> for MyColor {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct Def {
            r: f32,
            g: f32,
            b: f32,
            a: f32,
        }
        let d = Def::deserialize(deserializer)?;
        Ok(MyColor(Color::new(d.r, d.g, d.b, d.a)))
    }
}

impl DashPattern {
    pub fn texture_length(&self) -> usize {
        self.0.iter().map(|c| *c as usize).sum()
    }

    pub fn pattern_length(&self) -> f32 {
        // Divide by 10.0 to convert dash texel length to mm
        self.texture_length() as f32 / 10.0
    }

    // We'd like the pattern to end in the last solid dash, not the transparent one, that is the actual end.
    // That happens when v_len = (K * dash_len - last_gap_len), for some integer K > 0
    // So: K = (v_len + last_gap_len) / dash_len
    // We will hack the dash_len just a bit to get this effect.
    pub fn pattern_length_fixed(&self, v_len: f32) -> f32 {
        // A pattern of the form "X 0" is actually solid, so this fix doesn't apply
        if self.0.len() <= 2 && self.0.get(1).copied().unwrap_or(0) == 0 {
            return v_len;
        }
        let dash_len = self.pattern_length();
        let last_gap_len = if self.0.len().is_multiple_of(2) {
            self.0.last().map_or(0.0, |c| *c as f32 / 10.0)
        } else {
            0.0
        };
        let k = ((v_len + last_gap_len) / dash_len).ceil();
        let k = if k == 0.0 { 1.0 } else { k };
        dash_len / ((k * dash_len - last_gap_len) / v_len)
    }

    pub fn iter(&self) -> impl Iterator<Item = usize> {
        self.0.iter().map(|c| *c as usize)
    }
}

// For the Options UI
impl std::fmt::Display for DashPattern {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Since values in the dash are measured in 0.1mm units but the user expects millimeters, divide by 10.0 when formatting
        // and multiply when parsing.
        // We only print one decimal, and only if needed.
        fn fmt_value(x: u32) -> String {
            let mut s = format!("{:.1}", (x as f32) / 10.0);
            let s0: String = s.trim_end_matches('0').trim_end_matches('.').into();
            s.truncate(s0.len());
            s
        }
        let d = &self.0[..];
        match d {
            [] => {}
            [first, rest @ ..] => {
                write!(f, "{}", fmt_value(*first))?;
                for x in rest {
                    write!(f, " {}", fmt_value(*x))?;
                }
            }
        }
        Ok(())
    }
}

impl std::str::FromStr for DashPattern {
    type Err = std::num::ParseFloatError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let mut res = Vec::new();
        for sn in s.split_whitespace() {
            let x: f32 = sn.parse()?;
            res.push((x * 10.0).round() as u32);
        }
        // Do not build an empty pattern, that would be inconvenient later
        if res.is_empty() {
            res.push(100);
        }
        // This is not needed, but it is nice to see the length always even
        if !res.len().is_multiple_of(2) {
            res.push(0);
        }
        // TODO check max length
        Ok(DashPattern(res))
    }
}
