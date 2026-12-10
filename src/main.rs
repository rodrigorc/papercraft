use anyhow::{Context, Result};
use cancel_rw::{Cancellable, CancellationGuard, CancellationToken};
use cgmath::{Deg, Rad, Vector3, prelude::*};
use easy_imgui_window::{
    EventLoopExt,
    easy_imgui::{
        self as imgui, Color, ColorEditFlags, MouseButton, Vector2, id, lbl, lbl_id, vec2,
    },
    easy_imgui_renderer::{
        easy_imgui_opengl::{
            self as glr, BinderDrawFramebuffer, BinderFramebuffer, BinderReadFramebuffer,
            BinderRenderbuffer, GlContext, Rgba,
        },
        glow::{self, HasContext},
    },
    winit,
};
use egui::{AtomExt, Sense, Widget, epaint};
use fxhash::FxHashMap;
use image::{EncodableLayout, GenericImage, GenericImageView, Pixel};
use std::{
    io::Read,
    path::{Path, PathBuf},
    sync::{Arc, LazyLock, Mutex, atomic::AtomicPtr},
    time::Instant,
};
use tr::tr;
use winit::{event::WindowEvent, event_loop::EventLoop};

type Ui = imgui::Ui<Box<GlobalContext>>;

static MULTISAMPLES: &[i32] = &[16, 8, 4, 2];

mod config;
mod egui_filechooser;
mod paper;
mod printable;
mod semaphore;
mod ttf_subset;
mod util_3d;
mod util_gl;

use egui_filechooser as filechooser;

mod ui;
use ui::*;

mod version;
use version::Version;

static LOGO_IMG: LazyLock<image::RgbaImage> =
    LazyLock::new(|| load_image_from_memory(include_bytes!("papercraft.png"), true).unwrap());
static ICONS_IMG: LazyLock<image::RgbaImage> =
    LazyLock::new(|| load_image_from_memory(include_bytes!("icons.png"), true).unwrap());

const MPLUS_TTF: &[u8] = include_bytes!("MPLUS1p-Regular.ttf");
const FONT_SIZE: f32 = 3.0;

static MPLUS_FONT_TTF: LazyLock<ttf_subset::FontFile<'static>> =
    std::sync::LazyLock::new(|| ttf_subset::FontFile::parse_ttf(MPLUS_TTF).unwrap());

use paper::{
    EdgeIdPosition, FlapStyle, FoldStyle, IslandKey, PaperOptions, Papercraft,
    formats::{export_model_file, import_model_file},
};
use util_3d::{Matrix3, Point2};
use util_gl::{UniformQuad, Uniforms2D, Uniforms2DDash, Uniforms3D, Uniforms3DLine};

use clap::Parser;

use crate::{
    paper::{LineConfig, MoveInOrderDirection},
    util_3d::{TotalF32, to_epos2},
};

#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
/// Long
struct Cli {
    #[arg(value_name = "MODEL_FILE")]
    name: Option<PathBuf>,

    #[arg(
        short,
        long,
        help = tr!("Prevents editing of the model, useful as reference to build a real model")
    )]
    read_only: bool,
}

include!(concat!(env!("OUT_DIR"), "/locale/translators.rs"));

fn set_locale(locale: &str) {
    log::info!("Change locale to {locale}");
    translators::set_locale(locale);
    filechooser::set_locale(locale);
}

static LANGUAGES: &[(&str, &str)] = &[
    ("en", "English"),
    ("es", "Español"),
    ("fr", "Français"),
    ("de", "Deutsch"),
    ("ja", "日本語"),
];

fn main() {
    env_logger::Builder::new()
        .filter_level(log::LevelFilter::Info)
        .format_timestamp_millis()
        .parse_default_env()
        .init();

    let config = config::Config::load_or_default();
    log::info!("Restored config {config:?}");
    // Set the preferred language now for early messages
    set_locale(&config.locale);

    let cli = Cli::parse();

    if false {
        let event_loop = EventLoop::with_user_event().build().unwrap();

        let data = AppData { cli, config };
        let mut main = easy_imgui_window::AppHandler::<Box<GlobalContext>>::new(&event_loop, data);
        let icon = winit::window::Icon::from_rgba(
            LOGO_IMG.as_bytes().to_owned(),
            LOGO_IMG.width(),
            LOGO_IMG.height(),
        )
        .unwrap();
        let attrs = main.attributes();
        attrs.window_icon = Some(icon);
        attrs.title = tr!("Papercraft");

        let maybe_fatal = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            event_loop.run_app(&mut main).unwrap();
        }));
        // If it crashes try to save a backup
        if let Err(e) = maybe_fatal {
            CTX.store(std::ptr::null_mut(), std::sync::atomic::Ordering::Release);
            if let Some(ctx) = &main.app() {
                ctx.save_backup_on_panic();
            }
            std::panic::resume_unwind(e);
        }
    } else {
        let native_options = eframe::NativeOptions::default();
        let maybe_fatal = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            eframe::run_native(
                "Papercraft",
                native_options,
                Box::new(|cc| Ok(create_egui_app(cli, config, cc))),
            )
            .unwrap();
        }));
        // If it crashes try to save a backup
        if let Err(e) = maybe_fatal {
            CTX.store(std::ptr::null_mut(), std::sync::atomic::Ordering::Release);
            //if let Some(ctx) = &main.app() {
            //    ctx.save_backup_on_panic();
            //}
            std::panic::resume_unwind(e);
        }
    }
}

#[allow(dead_code)]
enum MainLoopEvent {
    Crash,
}

struct AppData {
    cli: Cli,
    config: config::Config,
}

static CTX: AtomicPtr<GlobalContext> = AtomicPtr::new(std::ptr::null_mut());

fn create_egui_app(
    cli: Cli,
    config: config::Config,
    cc: &eframe::CreationContext<'_>,
) -> Box<GlobalContext> {
    let mut fonts = egui::FontDefinitions::default();
    let mplus = String::from("M+1");
    fonts.font_data.insert(
        mplus.clone(),
        Arc::new(egui::FontData::from_static(MPLUS_TTF)),
    );
    fonts
        .families
        .entry(egui::FontFamily::Proportional)
        .or_default()
        .insert(0, mplus);
    //cc.egui_ctx.set_fonts(fonts);
    cc.egui_ctx.add_font(egui::FontInsert::new(
        "M+1",
        egui::FontData::from_static(MPLUS_TTF),
        vec![egui::InsertFontFamily {
            family: egui::FontFamily::Proportional,
            priority: egui::FontPriority::Highest,
        }],
    ));
    cc.egui_ctx.global_style_mut(|st| {
        st.text_styles.get_mut(&egui::TextStyle::Body).unwrap().size = 14.0;
        st.text_styles
            .get_mut(&egui::TextStyle::Button)
            .unwrap()
            .size = 14.0;
        st.text_styles
            .get_mut(&egui::TextStyle::Heading)
            .unwrap()
            .size = 16.0;
        st.interaction.selectable_labels = false;
    });

    let gl = cc.gl.clone().unwrap();

    // Initialize papercraft status
    let mut data = PapercraftContext::new(Papercraft::empty());
    let cmd_file_action = match cli {
        Cli {
            name: Some(name),
            read_only: false,
            ..
        } => Some(FileOperation::new(FileAction::ImportModel, name.clone())),
        Cli {
            name: Some(name),
            read_only: true,
            ..
        } => {
            // This will be rewritten when/if the file is loaded, but setting it here avoids a UI flicker
            data.ui.mode = MouseMode::ReadOnly;
            Some(FileOperation::new(
                FileAction::OpenCraftReadOnly,
                name.clone(),
            ))
        }
        _ => None,
    };

    let icons_img = load_image_from_memory_egui(include_bytes!("icons.png")).unwrap();
    let icons_tex = cc
        .egui_ctx
        .load_texture("icons", icons_img, egui::TextureOptions::default());
    let logo_img = load_image_from_memory_egui(include_bytes!("papercraft.png")).unwrap();
    let logo_tex = cc
        .egui_ctx
        .load_texture("logo", logo_img, egui::TextureOptions::default());
    let (idle_tx, idle_rx) = std::sync::mpsc::channel();

    let last_path = if let Some(file_op) = &cmd_file_action {
        file_op
            .file_name
            .parent()
            .map(|p| p.to_owned())
            .unwrap_or_default()
    } else {
        PathBuf::from(".")
    };

    let gl_model = GlModel::new(data.papercraft(), &gl).unwrap();
    let gl_view = GlView::new(data.papercraft(), &gl_model, &gl).unwrap();
    let gl_fixs = Arc::new(build_gl_fixs(gl).unwrap());

    let ctx = GlobalContext {
        config: config.clone(),
        gl_fixs,
        gl_model,
        gl_view,
        font_default: imgui::FontId::default(),
        font_default_size: 1.0,
        font_big_size: 1.0,
        font_small_size: 1.0,
        font_render_size: 1.0,
        icons_rect: [imgui::CustomRectIndex::default(); 3],
        logo_rect: imgui::CustomRectIndex::default(),
        icons_tex,
        logo_tex,
        idle_rx,
        idle_tx,
        data,
        file_name: None,
        rebuild: RebuildFlags::all(),
        sz_scene: vec2(1.0, 1.0),
        sz_paper: vec2(1.0, 1.0),
        scene_ui_status: Canvas3dStatus::default(),
        paper_ui_status: Canvas3dStatus::default(),
        config_opened: None,
        // Apply the configuration as soon as possible
        config_applied: Some(config.clone()),
        options_opened: None,
        options_applied: None,
        about_visible: false,
        current_version: Version::new(env!("CARGO_PKG_VERSION")),
        check_version_status: CheckVersionStatus::Idle,
        option_button_height: 0.0,
        file_dialog: None,
        filechooser_atlas: filechooser::build_custom_atlas(&cc.egui_ctx),
        file_operation: cmd_file_action,
        last_path,
        last_export: PathBuf::new(),
        last_export_filter: None,
        error_message: None,
        confirmable_action: None,
        quit_requested: None,
        title: String::new(),
        textures_to_delete: Vec::new(),
    };
    Box::new(ctx)
    //ctx.build_fonts(imgui.io_mut().font_atlas_mut());
}

#[allow(unreachable_code, unused_variables)]
impl easy_imgui_window::Application for Box<GlobalContext> {
    type UserEvent = MainLoopEvent;
    type Data = AppData;

    fn new(args: easy_imgui_window::Args<Self>) -> Box<GlobalContext> {
        let local_proxy = args.local_proxy();
        let easy_imgui_window::Args {
            window,
            data: AppData { cli, config },
            event_proxy,
            ..
        } = args;

        window.main_window().window().set_ime_allowed(true);
        let renderer = window.renderer();
        renderer.set_background_color(Some(Color::BLACK));
        let gl = renderer.gl_context().clone();
        let imgui = renderer.imgui();
        imgui.io_mut().set_allow_user_scaling(true);
        imgui.io_mut().nav_enable_keyboard(true);

        // Initialize papercraft status
        let mut data = PapercraftContext::new(Papercraft::empty());
        let cmd_file_action = match cli {
            Cli {
                name: Some(name),
                read_only: false,
                ..
            } => Some(FileOperation::new(FileAction::ImportModel, name.clone())),
            Cli {
                name: Some(name),
                read_only: true,
                ..
            } => {
                // This will be rewritten when/if the file is loaded, but setting it here avoids a UI flicker
                data.ui.mode = MouseMode::ReadOnly;
                Some(FileOperation::new(
                    FileAction::OpenCraftReadOnly,
                    name.clone(),
                ))
            }
            _ => None,
        };

        let last_path = if let Some(file_op) = &cmd_file_action {
            file_op
                .file_name
                .parent()
                .map(|p| p.to_owned())
                .unwrap_or_default()
        } else {
            PathBuf::new()
        };

        let gl_model = GlModel::new(data.papercraft(), &gl).unwrap();
        let gl_view = GlView::new(data.papercraft(), &gl_model, &gl).unwrap();
        let gl_fixs = Arc::new(build_gl_fixs(gl).unwrap());

        todo!();
        let ctx = GlobalContext {
            config: config.clone(),
            gl_fixs,
            gl_model,
            gl_view,
            font_default: imgui::FontId::default(),
            font_default_size: 1.0,
            font_big_size: 1.0,
            font_small_size: 1.0,
            font_render_size: 1.0,
            icons_rect: [imgui::CustomRectIndex::default(); 3],
            logo_rect: imgui::CustomRectIndex::default(),
            icons_tex: todo!(),
            logo_tex: todo!(),
            idle_rx: todo!(),
            idle_tx: todo!(),
            data,
            file_name: None,
            rebuild: RebuildFlags::all(),
            sz_scene: vec2(1.0, 1.0),
            sz_paper: vec2(1.0, 1.0),
            scene_ui_status: Canvas3dStatus::default(),
            paper_ui_status: Canvas3dStatus::default(),
            config_opened: None,
            // Apply the configuration as soon as possible
            config_applied: Some(config.clone()),
            options_opened: None,
            options_applied: None,
            about_visible: false,
            current_version: Version::new(env!("CARGO_PKG_VERSION")),
            check_version_status: CheckVersionStatus::Idle,
            option_button_height: 0.0,
            file_dialog: None,
            filechooser_atlas: filechooser::CustomAtlas::default(),
            file_operation: cmd_file_action,
            last_path,
            last_export: PathBuf::new(),
            last_export_filter: None,
            error_message: None,
            confirmable_action: None,
            quit_requested: None,
            title: String::new(),
            textures_to_delete: Vec::new(),
        };
        let mut ctx = Box::new(ctx);
        ctx.build_fonts(imgui.io_mut().font_atlas_mut());

        // SAFETY: This code will only be run once, and the ctx is in a box,
        // so it will not be moved around memory.
        // Using the pointer will still be technical UB, probably, but hopefully
        // we'll never need it.
        unsafe {
            CTX.store(&raw mut *ctx, std::sync::atomic::Ordering::Release);
            install_crash_backup(event_proxy.clone());
        }
        ctx
    }
    fn window_event(
        &mut self,
        args: easy_imgui_window::Args<Self>,
        _event: WindowEvent,
        res: easy_imgui_window::EventResult,
    ) {
        let easy_imgui_window::Args {
            window, event_loop, ..
        } = args;

        self.textures_to_delete.clear();

        if let Some(new_title) = self.updated_title() {
            window.main_window().window().set_title(new_title);
        }
        let imgui = window.imgui();

        if res.window_closed && self.quit_requested.is_none() {
            self.quit_requested = Some(self.check_modified());
            window.ping_user_input();
        }
        if self.quit_requested == Some(WithConfirm::Confirmed) {
            event_loop.exit();
        }
    }

    fn user_event(&mut self, _args: easy_imgui_window::Args<Self>, ev: MainLoopEvent) {
        match ev {
            MainLoopEvent::Crash => {
                //Fatal signal: it is about to be aborted, just stop whatever it is doing and
                //let the crash handler do its job.
                loop {
                    std::thread::park();
                }
            }
        }
    }
}

fn build_gl_fixs(gl: GlContext) -> Result<GlFixedObjects> {
    let prg_scene_solid =
        util_gl::program_from_source(&gl, include_str!("shaders/scene_solid.glsl"))
            .with_context(|| "scene_solid")?;
    let prg_scene_line = util_gl::program_from_source(&gl, include_str!("shaders/scene_line.glsl"))
        .with_context(|| "scene_line")?;
    let prg_paper_solid =
        util_gl::program_from_source(&gl, include_str!("shaders/paper_solid.glsl"))
            .with_context(|| "paper_solid")?;
    let prg_paper_line = util_gl::program_from_source(&gl, include_str!("shaders/paper_line.glsl"))
        .with_context(|| "paper_line")?;
    let prg_paper_line_dash =
        util_gl::program_from_source(&gl, include_str!("shaders/paper_line_dash.glsl"))
            .with_context(|| "paper_line_dash")?;
    let prg_quad = util_gl::program_from_source(&gl, include_str!("shaders/quad.glsl"))
        .with_context(|| "quad")?;
    let prg_text = util_gl::program_from_source(&gl, include_str!("shaders/text.glsl"))
        .with_context(|| "text")?;

    let vao = glr::VertexArray::generate(&gl)?;

    let fbo_scene = glr::Framebuffer::generate(&gl)?;
    let rbo_scene_color = glr::Renderbuffer::generate(&gl)?;
    let rbo_scene_depth = glr::Renderbuffer::generate(&gl)?;

    unsafe {
        let fb_binder = BinderFramebuffer::bind(&fbo_scene);

        let rb_binder = BinderRenderbuffer::bind(&rbo_scene_color);
        gl.renderbuffer_storage(rb_binder.target(), glow::RGBA8, 1, 1);
        gl.framebuffer_renderbuffer(
            fb_binder.target(),
            glow::COLOR_ATTACHMENT0,
            glow::RENDERBUFFER,
            Some(rbo_scene_color.id()),
        );

        rb_binder.rebind(&rbo_scene_depth);
        gl.renderbuffer_storage(rb_binder.target(), glow::DEPTH_COMPONENT, 1, 1);
        gl.framebuffer_renderbuffer(
            fb_binder.target(),
            glow::DEPTH_ATTACHMENT,
            glow::RENDERBUFFER,
            Some(rbo_scene_depth.id()),
        );
    }

    let fbo_paper = glr::Framebuffer::generate(&gl)?;
    let rbo_paper_color = glr::Renderbuffer::generate(&gl)?;
    let rbo_paper_stencil = glr::Renderbuffer::generate(&gl)?;

    unsafe {
        let fb_binder = BinderFramebuffer::bind(&fbo_paper);

        let rb_binder = BinderRenderbuffer::bind(&rbo_paper_color);
        gl.renderbuffer_storage(rb_binder.target(), glow::RGBA8, 1, 1);
        gl.framebuffer_renderbuffer(
            fb_binder.target(),
            glow::COLOR_ATTACHMENT0,
            glow::RENDERBUFFER,
            Some(rbo_paper_color.id()),
        );

        rb_binder.rebind(&rbo_paper_stencil);
        gl.renderbuffer_storage(rb_binder.target(), glow::STENCIL_INDEX, 1, 1);
        gl.framebuffer_renderbuffer(
            fb_binder.target(),
            glow::STENCIL_ATTACHMENT,
            glow::RENDERBUFFER,
            Some(rbo_paper_stencil.id()),
        );
    }

    Ok(GlFixedObjects {
        gl,
        vao,

        fbo_scene,
        rbo_scene_color,
        rbo_scene_depth,

        fbo_paper,
        rbo_paper_color,
        rbo_paper_stencil,

        prg_scene_solid,
        prg_scene_line,
        prg_paper_solid,
        prg_paper_line,
        prg_paper_line_dash,

        prg_quad,
        prg_text,

        font_tex: Mutex::new(None),
    })
}

struct GlFixedObjects {
    // The GL context is shared by all the GL objects, so it is kept here with
    // the rest of the fixed, non-model/view GL state.
    gl: GlContext,
    vao: glr::VertexArray,

    fbo_scene: glr::Framebuffer,
    rbo_scene_color: glr::Renderbuffer,
    rbo_scene_depth: glr::Renderbuffer,

    fbo_paper: glr::Framebuffer,
    rbo_paper_color: glr::Renderbuffer,
    rbo_paper_stencil: glr::Renderbuffer,

    prg_scene_solid: glr::Program,
    prg_scene_line: glr::Program,
    prg_paper_solid: glr::Program,
    prg_paper_line: glr::Program,
    prg_paper_line_dash: glr::Program,
    prg_quad: glr::Program,
    prg_text: glr::Program,

    font_tex: Mutex<Option<glow::Texture>>,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum FileAction {
    OpenCraft,
    OpenCraftReadOnly,
    SaveAsCraft,
    ImportModel,
    UpdateObj,
    ExportObj,
    GeneratePrintable,
}

impl FileAction {
    fn title(self) -> String {
        match self {
            FileAction::OpenCraft | FileAction::OpenCraftReadOnly => tr!("Opening..."),
            FileAction::SaveAsCraft => tr!("Saving..."),
            FileAction::ImportModel => tr!("Importing..."),
            FileAction::UpdateObj => tr!("Updating..."),
            FileAction::ExportObj => tr!("Exporting..."),
            FileAction::GeneratePrintable => tr!("Generating..."),
        }
    }
    fn is_save(self) -> bool {
        match self {
            FileAction::OpenCraft
            | FileAction::OpenCraftReadOnly
            | FileAction::ImportModel
            | FileAction::UpdateObj => false,
            FileAction::SaveAsCraft | FileAction::ExportObj | FileAction::GeneratePrintable => true,
        }
    }
}

#[derive(Debug)]
struct FileOperation {
    action: FileAction,
    file_name: PathBuf,
    file_format: Option<filechooser::FilterId>,
}

impl FileOperation {
    fn new(action: FileAction, file_name: impl Into<PathBuf>) -> FileOperation {
        Self::new_with_file_format(action, file_name, None)
    }
    fn new_with_file_format(
        action: FileAction,
        file_name: impl Into<PathBuf>,
        file_format: Option<filechooser::FilterId>,
    ) -> FileOperation {
        FileOperation {
            action,
            file_name: file_name.into(),
            file_format,
        }
    }
}

struct ConfirmableAction {
    title: String,
    message: String,
    action: MenuAction,
}

struct FontGlyphInvMap {
    custom: u16,
    map: FxHashMap<ttf_subset::GlyphId, u16>,
}

impl Default for FontGlyphInvMap {
    fn default() -> Self {
        FontGlyphInvMap {
            custom: 0xe000,
            map: FxHashMap::default(),
        }
    }
}
impl FontGlyphInvMap {
    fn unmap_glyph(&mut self, glyph_id: ttf_subset::GlyphId) -> u16 {
        let entry = self.map.entry(glyph_id);
        *entry.or_insert_with(|| {
            let c = self.custom;
            self.custom += 1;
            c
        })
    }
}

struct GlobalContext {
    config: config::Config,
    gl_fixs: Arc<GlFixedObjects>,
    gl_model: GlModel,
    gl_view: GlView,
    font_default: imgui::FontId,
    font_default_size: f32,
    font_big_size: f32,
    font_small_size: f32,
    font_render_size: f32,
    icons_rect: [imgui::CustomRectIndex; 3],
    logo_rect: imgui::CustomRectIndex,
    icons_tex: egui::TextureHandle,
    logo_tex: egui::TextureHandle,
    idle_tx: std::sync::mpsc::Sender<Box<dyn FnOnce(&egui::Context, &mut GlobalContext) + Send>>,
    idle_rx: std::sync::mpsc::Receiver<Box<dyn FnOnce(&egui::Context, &mut GlobalContext) + Send>>,
    data: PapercraftContext,
    file_name: Option<PathBuf>,
    rebuild: RebuildFlags,
    sz_scene: Vector2,
    sz_paper: Vector2,
    scene_ui_status: Canvas3dStatus,
    paper_ui_status: Canvas3dStatus,
    config_opened: Option<config::Config>,
    config_applied: Option<config::Config>,
    options_opened: Option<PaperOptions>,
    // the .1 is true if the Options was accepted,
    // false, when doing an "Undo".
    options_applied: Option<(Box<PaperOptions>, bool)>,
    option_button_height: f32,
    about_visible: bool,
    current_version: Version,
    check_version_status: CheckVersionStatus,
    file_dialog: Option<FileDialog>,
    filechooser_atlas: filechooser::CustomAtlas,
    file_operation: Option<FileOperation>,
    last_path: PathBuf,
    last_export: PathBuf,
    last_export_filter: Option<filechooser::FilterId>,
    error_message: Option<String>,
    confirmable_action: Option<ConfirmableAction>,
    quit_requested: Option<WithConfirm>,
    title: String,
    // If a texture is added to a window-list, but then deleted, it should be kept alive until after the render.
    textures_to_delete: Vec<glr::Texture>,
}

struct FileDialog {
    chooser: filechooser::FileChooser,
    preview_file: Option<PathBuf>,
    thumbnail_cancellation_guard: Option<CancellationGuard>,
    tex: Option<(egui::TextureHandle, egui::Vec2)>,
    title: String,
    action: FileAction,
    confirm: Option<PathBuf>,
}

impl FileDialog {
    fn new(chooser: filechooser::FileChooser, title: String, action: FileAction) -> FileDialog {
        FileDialog {
            chooser,
            preview_file: None,
            thumbnail_cancellation_guard: None,
            tex: None,
            title,
            action,
            confirm: None,
        }
    }
}

impl filechooser::PreviewBuilder for &Option<(egui::TextureHandle, egui::Vec2)> {
    fn width(&self) -> f32 {
        match self {
            Some(_) => 256.0,
            None => 0.0,
        }
    }

    fn do_ui(&mut self, ui: &mut egui::Ui, _chooser: &filechooser::FileChooser) {
        let Some((tex, _)) = self.as_ref() else {
            return;
        };
        let ui_rect = ui.available_rect_before_wrap();
        ui.place(
            ui_rect,
            egui::Image::new(tex).fit_to_exact_size(ui_rect.size()),
        );
    }
}

fn load_thumbnail(full_name: &Path, ct: &CancellationToken) -> Result<image::RgbaImage> {
    let fs = std::fs::File::open(full_name)?;
    let fs = Cancellable::new(fs, ct.clone());
    let fs = std::io::BufReader::new(fs);
    let mut zip = zip::ZipArchive::new(fs)?;
    let mut zthumb = zip.by_name("thumb.png")?;
    let mut data = Vec::new();
    zthumb.read_to_end(&mut data)?;
    let rdr = std::io::Cursor::new(&data);
    let rdr = Cancellable::new(rdr, ct.clone());
    let mut ir = image::ImageReader::new(rdr);
    ir.set_format(image::ImageFormat::Png);
    let img = ir.decode()?;
    let img = img.to_rgba8();
    Ok(img)
}

#[derive(Debug)]
enum CheckVersionStatus {
    Idle,
    Checking,
    Newer(Version, String), // String is the url
    Current,
    Error(String),
}

#[derive(Debug)]
enum ViewSetting {
    ShowTextures,
    Show3dLines,
    ShowFlaps,
    XraySelection,
    ShowTexts,
    DrawPaper,
    HighlightOverlaps,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum WithConfirm {
    Requested,
    Confirmed,
}

#[derive(Debug)]
enum MenuAction {
    Open(WithConfirm),
    Save,
    SaveAs,
    ImportModel(WithConfirm),
    UpdateModel(WithConfirm),
    ExportObj,
    GeneratePrintable,
    Quit(WithConfirm),
    ResetViews,
    Undo,
    MoveLabels(MoveInOrderDirection),
    ReorderLabels,
    ToggleSettings,
    ToggleDocProperties { ignore_changes: bool },
    RepackIslands { alphabetically: bool },
    ToggleViewSetting(ViewSetting),
}

#[allow(clippy::collapsible_if)]
impl GlobalContext {
    fn modifiable(&self) -> bool {
        self.data.ui.mode != MouseMode::ReadOnly
    }

    fn new_version_result(&mut self, version: Result<(Version, String)>) {
        self.check_version_status = match version {
            Ok((ver, url)) => {
                if ver > self.current_version {
                    CheckVersionStatus::Newer(ver, url)
                } else {
                    CheckVersionStatus::Current
                }
            }
            Err(err) => CheckVersionStatus::Error(err.to_string()),
        };
    }

    fn build_ui(&mut self, ui: &Ui) -> Option<MenuAction> {
        // TOOLBAR
        // SCENE / PAPER
        // STATUS

        self.build_options_dialog(ui);

        None
    }

    fn build_options_dialog(&mut self, ui: &Ui) {
        let Some(options) = self.options_opened.take() else {
            return;
        };
        let modifiable = self.modifiable();
        let mut options_opened = true;
        ui.set_next_window_size(
            if modifiable {
                vec2(650.0, 400.0)
            } else {
                vec2(300.0, 100.0)
            },
            imgui::Cond::Once,
        );
        ui.window_config(lbl_id(tr!("Document properties"), "options"))
            .open(&mut options_opened)
            .flags(imgui::WindowFlags::NoScrollbar)
            .with_always(|opened| {
                if opened {
                    if modifiable {
                        let (keep_opened, apply) =
                            self.build_full_options_inner_dialog(ui, options);
                        self.options_opened = keep_opened;
                        if let Some(apply_options) = apply {
                            // Don't apply the options immediately because we are in the middle of a render,
                            // and that could cause inconsistencies
                            self.options_applied = Some((Box::new(apply_options), true));
                        }
                    } else {
                        self.options_opened = Some(options);
                    }
                } else {
                    self.options_opened = Some(options);
                }
            });

        // If the window was closed with the X
        if !options_opened {
            self.options_opened = None;
        }
    }

    fn build_full_options_inner_dialog(
        &mut self,
        ui: &Ui,
        mut options: PaperOptions,
    ) -> (Option<PaperOptions>, Option<PaperOptions>) {
        let size = Vector2::from(ui.get_content_region_avail());
        let font_sz = ui.get_font_size();
        ui.child_config(lbl("options"))
            .size(vec2(size.x, -self.option_button_height))
            .window_flags(imgui::WindowFlags::HorizontalScrollbar)
            .with(|| {
                ui.tree_node_config(lbl_id(tr!("Model"), "model"))
                    .flags(imgui::TreeNodeFlags::Framed)
                    .with(|| {
                        // Model scale and size
                        build_length(
                            ui,
                            &mut options.scale,
                            &tr!("Scale"),
                            "",
                            0.0,
                            font_sz * 3.0,
                            "scale",
                        );

                        let bbox = self.data.papercraft().model().bounding_box();
                        let unscaled_size = bbox.1 - bbox.0;
                        let Vector3 {
                            x: mut size_x,
                            y: mut size_y,
                            z: mut size_z,
                        } = unscaled_size * options.scale;

                        ui.same_line_ex(imgui::SameLine::Spacing(font_sz * 3.0));

                        ui.text(&tr!("Real size (mm)"));
                        ui.same_line();

                        ui.set_next_item_width(font_sz * 3.0);
                        ui.with_disabled(unscaled_size.x == 0.0, || {
                            if ui
                                .input_float_config(lbl_id("", "size_x"), &mut size_x)
                                .display_format(imgui::FloatFormat::F(0))
                                .build()
                            {
                                if size_x > 0.0 {
                                    options.scale = size_x / unscaled_size.x;
                                }
                            }
                        });

                        ui.same_line_ex(imgui::SameLine::Spacing(0.0));
                        ui.text("×");
                        ui.same_line_ex(imgui::SameLine::Spacing(0.0));

                        ui.set_next_item_width(font_sz * 3.0);
                        ui.with_disabled(unscaled_size.y == 0.0, || {
                            if ui
                                .input_float_config(lbl_id("", "size_y"), &mut size_y)
                                .display_format(imgui::FloatFormat::F(0))
                                .build()
                            {
                                if size_y > 0.0 {
                                    options.scale = size_y / unscaled_size.y;
                                }
                            }
                        });

                        ui.same_line_ex(imgui::SameLine::Spacing(0.0));
                        ui.text("×");
                        ui.same_line_ex(imgui::SameLine::Spacing(0.0));

                        ui.set_next_item_width(font_sz * 3.0);
                        ui.with_disabled(unscaled_size.z == 0.0, || {
                            if ui
                                .input_float_config(lbl_id("", "size_z"), &mut size_z)
                                .display_format(imgui::FloatFormat::F(0))
                                .build()
                            {
                                if size_z > 0.0 {
                                    options.scale = size_z / unscaled_size.z;
                                }
                            }
                        });

                        // Fix the scale to a sane value
                        options.scale = options.scale.max(0.0);

                        // Texture options
                        ui.with_disabled(!self.data.papercraft().model().has_textures(), || {
                            ui.checkbox(lbl_id(tr!("Textured"), "textured"), &mut options.texture);
                            ui.same_line_ex(imgui::SameLine::Spacing(font_sz * 3.0));
                            ui.checkbox(
                                lbl_id(tr!("Texture filter"), "tex_filter"),
                                &mut options.tex_filter,
                            );
                        });

                        ui.tree_node_config(lbl_id(tr!("Flaps"), "flaps")).with(|| {
                            static FLAP_STYLES: &[FlapStyle] = &[
                                FlapStyle::Textured,
                                FlapStyle::HalfTextured,
                                FlapStyle::White,
                                FlapStyle::None,
                            ];
                            fn fmt_flap_style(s: FlapStyle) -> String {
                                match s {
                                    FlapStyle::Textured => tr!("FlapStyle" => "Textured"),
                                    FlapStyle::HalfTextured => tr!("FlapStyle" => "Half textured"),
                                    FlapStyle::White => tr!("FlapStyle" => "White"),
                                    FlapStyle::None => tr!("FlapStyle" => "None"),
                                }
                            }

                            ui.align_text_to_frame_padding();
                            ui.text(&tr!("Style"));
                            ui.same_line();
                            ui.set_next_item_width(font_sz * 8.0);
                            ui.combo(
                                lbl_id("", "style"),
                                FLAP_STYLES.iter().copied(),
                                fmt_flap_style,
                                &mut options.flap_style,
                            );

                            ui.same_line_ex(imgui::SameLine::Spacing(font_sz * 2.0));

                            ui.align_text_to_frame_padding();
                            ui.text(&tr!("Shadow"));
                            ui.same_line();
                            ui.set_next_item_width(font_sz * 4.0);
                            ui.slider_float_config(
                                lbl_id("", "shadow"),
                                &mut options.shadow_flap_alpha,
                            )
                            .range(0.0, 1.0)
                            .display_format(imgui::FloatFormat::F(2))
                            .build();

                            ui.same_line_ex(imgui::SameLine::Spacing(font_sz * 2.0));

                            ui.checkbox(
                                lbl_id(tr!("Double flap"), "doubleflap"),
                                &mut options.flap_double,
                            );

                            build_length(
                                ui,
                                &mut options.flap_width,
                                &tr!("Width"),
                                &tr!("mm"),
                                0.0,
                                font_sz * 3.0,
                                "width",
                            );
                            options.flap_width = options.flap_width.max(0.0);

                            ui.same_line_ex(imgui::SameLine::OffsetFromStart(
                                font_sz * (12.0 + 1.5),
                            ));

                            build_length(
                                ui,
                                &mut options.flap_angle,
                                &tr!("Angle"),
                                &tr!("deg"),
                                0.0,
                                font_sz * 3.0,
                                "angle",
                            );
                            options.flap_angle = options.flap_angle.clamp(0.0, 180.0);
                        });
                        ui.tree_node_config(lbl_id(tr!("Folds"), "folds")).with(|| {
                            ui.with_disabled(matches!(options.fold_style, FoldStyle::None), || {
                                // These don't use LineConfig in Options for historic reasons.
                                let mut fold_line = LineConfig {
                                    thick: options.fold_line_width,
                                    color: options.fold_line_color.0,
                                };
                                build_line_config(
                                    ui,
                                    &mut fold_line,
                                    &tr!("Line"),
                                    &tr!("mm"),
                                    font_sz * 4.0,
                                    font_sz * 3.0,
                                    "color",
                                );
                                options.fold_line_width = fold_line.thick.max(0.0);
                                options.fold_line_color.0 = fold_line.color;

                                ui.align_text_to_frame_padding();
                                ui.text(&tr!("Patterns:"));
                                ui.same_line();
                                ui.text_disabled("(?)");
                                ui.with_item_tooltip(|| {
                                    ui.with_push(imgui::TextWrapPos(font_sz * 20.0), || {
                                        ui.text(&tr!("Patterns are written as a list of numbers, each a length in millimeters (with 0.1 mm precision) representing the lengths of \"dash-space-dash-space\"."));
                                    });
                                });
                                ui.same_line();
                                ui.text(&tr!("Mountains"));
                                ui.same_line();
                                ui.set_next_item_width(font_sz * 8.0);
                                let mut mpat = options.fold_pattern_mountain.to_string();
                                if ui.input_text_config(lbl_id("", "mountain_pattern"), &mut mpat)
                                    .build()
                                {
                                    if let Ok(dash) = mpat.parse() {
                                        options.fold_pattern_mountain = dash;
                                    }
                                }
                                ui.same_line();
                                ui.text(&tr!("Valleys"));
                                ui.same_line();
                                ui.set_next_item_width(font_sz * 8.0);
                                let mut mpat = options.fold_pattern_valley.to_string();
                                if ui.input_text_config(lbl_id("", "valley_pattern"), &mut mpat)
                                    .build()
                                {
                                    if let Ok(dash) = mpat.parse() {
                                        options.fold_pattern_valley = dash;
                                    }
                                }
                            });

                            build_length(
                                ui,
                                &mut options.hidden_line_angle,
                                &tr!("Hidden fold angle"),
                                &tr!("deg"),
                                0.0,
                                font_sz * 3.0,
                                "hiddenangle",
                            );
                            options.hidden_line_angle = options.hidden_line_angle.clamp(0.0, 180.0);
                        });
                    });
                ui.tree_node_config(lbl_id(tr!("Layout"), "layout"))
                    .flags(imgui::TreeNodeFlags::Framed)
                    .with(|| {
                        let mut i = options.pages as _;
                        ui.align_text_to_frame_padding();
                        ui.text(&tr!("Pages"));
                        ui.same_line();
                        ui.set_next_item_width(font_sz * 5.5);
                        ui.input_int_config(lbl_id("", "pages"), &mut i).build();
                        options.pages = i.clamp(1, 1000) as _;

                        ui.same_line_ex(imgui::SameLine::Spacing(font_sz * 1.5));

                        let mut i = options.page_cols as _;
                        ui.align_text_to_frame_padding();
                        ui.text(&tr!("Columns"));
                        ui.same_line();
                        ui.set_next_item_width(font_sz * 5.5);
                        ui.input_int_config(lbl_id("", "cols"), &mut i).build();
                        options.page_cols = i.clamp(1, 1000) as _;

                        ui.set_next_item_width(font_sz * 11.0);
                        ui.checkbox(
                            lbl_id(tr!("Print Papercraft signature"), "signature"),
                            &mut options.show_self_promotion,
                        );

                        ui.same_line_ex(imgui::SameLine::Spacing(font_sz * 3.0));
                        ui.set_next_item_width(font_sz * 11.0);
                        ui.checkbox(
                            lbl_id(tr!("Print page number"), "page_num"),
                            &mut options.show_page_number,
                        );

                        static EDGE_ID_POSITIONS: &[EdgeIdPosition] = &[
                            EdgeIdPosition::None,
                            EdgeIdPosition::Outside,
                            EdgeIdPosition::Inside,
                        ];
                        fn fmt_edge_id_position(s: EdgeIdPosition) -> String {
                            match s {
                                EdgeIdPosition::None => tr!("EdgeIdPos" => "None"),
                                EdgeIdPosition::Outside => tr!("EdgeIdPos" => "Outside"),
                                EdgeIdPosition::Inside => tr!("EdgeIdPos" => "Inside"),
                            }
                        }
                        ui.align_text_to_frame_padding();
                        ui.text(&tr!("Edge id position"));
                        ui.same_line();
                        ui.set_next_item_width(font_sz * 6.0);
                        ui.combo(
                            lbl_id("", "edge_id_pos"),
                            EDGE_ID_POSITIONS.iter().copied(),
                            fmt_edge_id_position,
                            &mut options.edge_id_position,
                        );

                        ui.same_line_ex(imgui::SameLine::Spacing(font_sz * 1.5));

                        ui.with_disabled(options.edge_id_position == EdgeIdPosition::None, || {
                            build_length(
                                ui,
                                &mut options.edge_id_font_size,
                                &tr!("Edge id font size"),
                                &tr!("pt"),
                                0.0,
                                font_sz * 3.0,
                                "edgefont",
                            );
                            options.edge_id_font_size = options.edge_id_font_size.clamp(1.0, 72.0);
                        });

                        ui.checkbox(
                            lbl_id(tr!("Piece names only"), "only_islands"),
                            &mut options.island_name_only,
                        );
                    });
                ui.tree_node_config(lbl_id(tr!("Paper size"), "papersize"))
                    .flags(imgui::TreeNodeFlags::Framed)
                    .with(|| {
                        build_length(
                            ui,
                            &mut options.page_size.0,
                            &tr!("Width"),
                            &tr!("mm"),
                            0.0,
                            font_sz * 3.0,
                            "width",
                        );
                        options.page_size.0 = options.page_size.0.max(1.0);
                        ui.same_line_ex(imgui::SameLine::Spacing(font_sz * 1.5));
                        build_length(
                            ui,
                            &mut options.page_size.1,
                            &tr!("Height"),
                            &tr!("mm"),
                            0.0,
                            font_sz * 3.0,
                            "height",
                        );
                        options.page_size.1 = options.page_size.1.max(1.0);
                        ui.same_line_ex(imgui::SameLine::Spacing(font_sz * 1.5));
                        let mut resolution = options.resolution as f32;
                        build_length(
                            ui,
                            &mut resolution,
                            &tr!("Resolution"),
                            &tr!("dpi"),
                            0.0,
                            font_sz * 3.0,
                            "dpi",
                        );
                        options.resolution = (resolution as u32).max(1);

                        struct PaperSize {
                            name: &'static str,
                            size: Vector2,
                        }

                        static PAPER_SIZES: &[PaperSize] = &[
                            PaperSize {
                                name: "A4",
                                size: vec2(210.0, 297.0),
                            },
                            PaperSize {
                                name: "A3",
                                size: vec2(297.0, 420.0),
                            },
                            PaperSize {
                                name: "Letter",
                                size: vec2(215.9, 279.4),
                            },
                            PaperSize {
                                name: "Legal",
                                size: vec2(215.9, 355.6),
                            },
                        ];

                        let portrait = options.page_size.1 >= options.page_size.0;
                        let paper_size = vec2(options.page_size.0, options.page_size.1);
                        let paper_size = PAPER_SIZES.iter().find(|s| {
                            s.size == paper_size || s.size == vec2(paper_size.y, paper_size.x)
                        });
                        ui.set_next_item_width(font_sz * 8.0);
                        ui.combo_config(lbl_id("", "Paper"))
                            .preview_value_opt(paper_size.map(|p| p.name))
                            .with(|| {
                                for op in PAPER_SIZES {
                                    if ui
                                        .selectable_config(lbl(op.name))
                                        .selected(paper_size.is_some_and(|p| std::ptr::eq(p, op)))
                                        .build()
                                    {
                                        options.page_size = (op.size.x, op.size.y);
                                        if !portrait {
                                            std::mem::swap(
                                                &mut options.page_size.0,
                                                &mut options.page_size.1,
                                            );
                                        }
                                    }
                                }
                            });
                        let mut new_portrait = portrait;
                        if ui
                            .radio_button_config(lbl_id(tr!("Portrait"), "portrait"), portrait)
                            .build()
                        {
                            new_portrait = true;
                        }
                        if ui
                            .radio_button_config(lbl_id(tr!("Landscape"), "landscape"), !portrait)
                            .build()
                        {
                            new_portrait = false;
                        }
                        if portrait != new_portrait {
                            std::mem::swap(&mut options.page_size.0, &mut options.page_size.1);
                        }
                    });

                ui.tree_node_config(lbl_id(tr!("User interface"), "ui"))
                    .flags(imgui::TreeNodeFlags::Framed)
                    .with(|| {
                        ui.child_config(lbl_id("", "w3d"))
                            .size(vec2(290.0, 0.0))
                            .child_flags(imgui::ChildFlags::AutoResizeY)
                            .window_flags(imgui::WindowFlags::NoScrollbar)
                            .with(|| {
                                ui.tree_node_config(lbl_id(tr!("3D view"), "3d"))
                                    .flags(
                                        imgui::TreeNodeFlags::SpanFullWidth
                                            | imgui::TreeNodeFlags::DefaultOpen,
                                    )
                                    .with(|| {
                                        build_color(
                                            ui,
                                            &mut options.scene_bg_color.0,
                                            &tr!("Background"),
                                            font_sz * 6.0,
                                            "bg",
                                            ColorEditFlags::NoAlpha,
                                        );
                                        build_line_config(
                                            ui,
                                            &mut options.line3d_normal,
                                            &tr!("Folds"),
                                            &tr!("px"),
                                            font_sz * 6.0,
                                            font_sz * 3.0,
                                            "normal",
                                        );
                                        build_line_config(
                                            ui,
                                            &mut options.line3d_rim,
                                            &tr!("Rims"),
                                            &tr!("px"),
                                            font_sz * 6.0,
                                            font_sz * 3.0,
                                            "rim",
                                        );
                                        build_line_config(
                                            ui,
                                            &mut options.line3d_rim_tab,
                                            &tr!("Rims with tab"),
                                            &tr!("px"),
                                            font_sz * 6.0,
                                            font_sz * 3.0,
                                            "rimtab",
                                        );
                                        build_line_config(
                                            ui,
                                            &mut options.line3d_cut,
                                            &tr!("Cuts"),
                                            &tr!("px"),
                                            font_sz * 6.0,
                                            font_sz * 3.0,
                                            "cut",
                                        );
                                    });
                            });

                        ui.same_line();

                        ui.child_config(lbl_id("", "wpaper"))
                            .size(vec2(290.0, 0.0))
                            .child_flags(imgui::ChildFlags::AutoResizeY)
                            .window_flags(imgui::WindowFlags::NoScrollbar)
                            .with(|| {
                                ui.tree_node_config(lbl_id(tr!("Paper view"), "paper"))
                                    .flags(
                                        imgui::TreeNodeFlags::SpanFullWidth
                                            | imgui::TreeNodeFlags::DefaultOpen,
                                    )
                                    .with(|| {
                                        build_color(
                                            ui,
                                            &mut options.paper_bg_color.0,
                                            &tr!("Background"),
                                            font_sz * 6.0,
                                            "bg",
                                            ColorEditFlags::NoAlpha,
                                        );
                                        build_color(
                                            ui,
                                            &mut options.paper_color.0,
                                            &tr!("Paper"),
                                            font_sz * 6.0,
                                            "paper",
                                            ColorEditFlags::NoAlpha,
                                        );
                                        build_color(
                                            ui,
                                            &mut options.paper_highlight_color.0,
                                            &tr!("Highlight"),
                                            font_sz * 6.0,
                                            "paper_hl",
                                            ColorEditFlags::empty(),
                                        );

                                        ui.align_text_to_frame_padding();
                                        ui.text(&tr!("Margins"));
                                        ui.with_push(imgui::Indent(1.0 * font_sz), || {
                                            build_length(
                                                ui,
                                                &mut options.margin.0,
                                                &tr!("top"),
                                                &tr!("mm"),
                                                font_sz * 6.0,
                                                font_sz * 3.0,
                                                "top",
                                            );
                                            build_length(
                                                ui,
                                                &mut options.margin.1,
                                                &tr!("left"),
                                                &tr!("mm"),
                                                font_sz * 6.0,
                                                font_sz * 3.0,
                                                "left",
                                            );
                                            build_length(
                                                ui,
                                                &mut options.margin.2,
                                                &tr!("right"),
                                                &tr!("mm"),
                                                font_sz * 6.0,
                                                font_sz * 3.0,
                                                "right",
                                            );
                                            build_length(
                                                ui,
                                                &mut options.margin.3,
                                                &tr!("bottom"),
                                                &tr!("mm"),
                                                font_sz * 6.0,
                                                font_sz * 3.0,
                                                "bottom",
                                            );
                                        });
                                    });
                            });

                        if center_button(
                            ui,
                            tr!("Reset to UI defaults"),
                            "default",
                            ui.get_content_region_avail().x,
                        ) {
                            options.set_ui_defaults();
                        }
                    });
            });

        let mut options_opened = Some(options);
        let mut apply_options = None;

        let pos1 = Vector2::from(ui.get_cursor_screen_pos());
        ui.separator();
        if ui
            .button_config(lbl_id(tr!("OK"), "ok"))
            .size(vec2(100.0, 0.0))
            .build()
        {
            apply_options = options_opened.take();
        }
        ui.same_line();
        if ui
            .button_config(lbl_id(tr!("Cancel"), "cancel"))
            .size(vec2(100.0, 0.0))
            .build()
        {
            options_opened = None;
        }
        ui.same_line();
        if ui
            .button_config(lbl_id(tr!("Apply"), "apply"))
            .size(vec2(100.0, 0.0))
            .build()
        {
            apply_options.clone_from(&options_opened);
        }
        // Compute the height of the buttons to avoid having an external scrollbar
        let pos2 = Vector2::from(ui.get_cursor_screen_pos());
        self.option_button_height = pos2.y - pos1.y;

        (options_opened, apply_options)
    }

    fn check_modified(&self) -> WithConfirm {
        if self.data.modified {
            WithConfirm::Requested
        } else {
            WithConfirm::Confirmed
        }
    }

    fn run_menu_action(&mut self, ui: &Ui, menu_action: MenuAction) {
        let mut open_file_dialog = false;

        match menu_action {
            MenuAction::GeneratePrintable => {
                use std::ffi::OsStr;

                let (last_path, last_file) = if self.last_export.as_os_str().is_empty() {
                    (self.last_path.as_path(), OsStr::new(""))
                } else {
                    let last_path = self.last_export.parent().unwrap_or_else(|| Path::new(""));
                    let last_file = self.last_export.file_name().unwrap_or_default();
                    (last_path, last_file)
                };
                let mut chooser = filechooser::FileChooser::new();
                let _ = chooser.set_path(last_path);
                chooser.set_file_name(last_file);
                chooser.add_filter(filters::pdf());
                chooser.add_filter(filters::svg());
                chooser.add_filter(filters::svg_multipage());
                chooser.add_filter(filters::png());
                chooser.add_filter(filters::all_files());
                if let Some(f) = self.last_export_filter {
                    chooser.set_active_filter(f);
                }
                /*
                self.file_dialog = Some(FileDialog::new(
                    chooser,
                    tr!("Generate Printable..."),
                    FileAction::GeneratePrintable,
                ));
                 */
                open_file_dialog = true;
            }
            MenuAction::ToggleDocProperties { ignore_changes } => {
                match &self.options_opened {
                    // Open properties
                    None => {
                        self.options_opened = Some(self.data.papercraft().options().clone());
                    }
                    // Selecting the menu discards the changes, as if Cancel is pressed.
                    // The hotkey closes the options only if nothing was changed, else you
                    // should press Ok or Cancel.
                    Some(op) if ignore_changes || op == self.data.papercraft().options() => {
                        self.options_opened = None;
                    }
                    // keep as is
                    _ => {}
                }
            }
            _ => (),
        }

        // There are two Wait modals and two Error modals. One pair over the FileDialog, the other to be opened directly ("Save").
        if open_file_dialog {
            ui.open_popup(id("file_dialog_modal"));
        }
    }

    fn thumbnail_loaded_egui(
        &mut self,
        ctx: &egui::Context,
        full_path: PathBuf,
        ct: CancellationToken,
        maybe_img: Option<image::RgbaImage>,
    ) -> bool {
        if maybe_img.is_some() {
            log::info!("Thumbnail loaded {}", full_path.display());
        }

        match self.file_dialog.as_mut() {
            // If the datadialog is still opened and the proper file selected
            Some(fd)
                if fd
                    .thumbnail_cancellation_guard
                    .as_ref()
                    .is_some_and(|ctc| ctc.0 == ct) =>
            {
                fd.tex = match maybe_img {
                    None => None,
                    Some(img) => {
                        let size = [img.width() as _, img.height() as _];
                        let pixels = img.as_flat_samples();
                        let cimg =
                            egui::ColorImage::from_rgba_unmultiplied(size, pixels.as_slice());
                        let tex =
                            ctx.load_texture("thumbnail", cimg, egui::TextureOptions::default());
                        Some((tex, egui::Vec2::new(size[0] as f32, size[1] as f32)))
                    }
                };
                true
            }
            _ => {
                log::error!("Thumbnail discarded {}", full_path.display());
                false
            }
        }
    }

    fn add_rebuild(&mut self, flags: RebuildFlags) {
        self.rebuild.insert(flags);
    }
    fn set_mouse_mode(&mut self, mode: MouseMode) {
        self.data.ui.mode = mode;
        self.add_rebuild(
            RebuildFlags::SELECTION | RebuildFlags::SCENE_REDRAW | RebuildFlags::PAPER_REDRAW,
        );
    }

    fn title(&self, with_unsaved_check: bool) -> String {
        let unsaved = if with_unsaved_check && self.data.modified {
            "*"
        } else {
            ""
        };
        let app_name = tr!("Papercraft");
        match &self.file_name {
            Some(f) => {
                let name = if let Some(name) = f.file_name() {
                    name.to_string_lossy()
                } else {
                    f.as_os_str().to_string_lossy()
                };
                format!("{unsaved}{name} - {app_name}")
            }
            None => {
                if unsaved.is_empty() {
                    app_name
                } else {
                    format!("{unsaved} - {app_name}")
                }
            }
        }
    }
    fn updated_title(&mut self) -> Option<&str> {
        let new_title = self.title(true);
        if new_title == self.title {
            None
        } else {
            self.title = new_title;
            Some(&self.title)
        }
    }
    fn run_file_action(
        &mut self,
        imgui: Option<&imgui::Context>,
        action: &FileOperation,
    ) -> Result<()> {
        let file_name = action.file_name.as_ref();
        match action.action {
            FileAction::OpenCraft => {
                self.open_craft(file_name)?;
                self.file_name = Some(file_name.to_owned());
            }
            FileAction::OpenCraftReadOnly => {
                self.open_craft(file_name)?;
                self.data.ui.mode = MouseMode::ReadOnly;
                self.file_name = Some(file_name.to_owned());
            }
            FileAction::SaveAsCraft => {
                let mut thumbnail = self.create_thumbnail();
                // PNG files are not premultiplied, but the redered framebuffer is
                demultiply_image(&mut thumbnail);
                self.save_as_craft(file_name, Some(thumbnail))?;
                self.data.modified = false;
                self.file_name = Some(file_name.to_owned());
            }
            FileAction::ImportModel => {
                let is_native = self.import_model(file_name)?;
                if is_native {
                    // just like "open"
                    self.file_name = Some(file_name.to_owned());
                } else {
                    self.data.modified = true;
                    self.file_name = None;
                }
            }
            FileAction::UpdateObj => {
                self.update_obj(file_name)?;
                self.data.modified = true;
            }
            FileAction::ExportObj => self.export_obj(file_name)?,
            FileAction::GeneratePrintable => {
                self.generate_printable(None, file_name, action.file_format)?;
            }
        }
        Ok(())
    }
    fn open_craft(&mut self, file_name: &Path) -> Result<()> {
        let fs = std::fs::File::open(file_name)
            .with_context(|| tr!("Error opening file {}", file_name.display()))?;
        let fs = std::io::BufReader::new(fs);
        let papercraft = Papercraft::load(fs)
            .with_context(|| tr!("Error loading file {}", file_name.display()))?;
        self.load_papercraft(papercraft)?;
        self.data.reset_views(self.sz_scene, self.sz_paper);
        if let Some(o) = self.options_opened.as_mut() {
            *o = self.data.papercraft().options().clone();
        }
        self.rebuild = RebuildFlags::all();
        Ok(())
    }

    fn create_thumbnail(&self) -> image::RgbaImage {
        const IMG_WIDTH: i32 = 256;
        const IMG_HEIGHT: i32 = 256;

        // Render the scene to a new framebuffer. We could just capture the current scene,
        // but then the camera view and render options would be arbitrary.
        let gl = &self.gl_fixs.gl;
        let fbo = glr::Framebuffer::generate(gl).unwrap();
        let rbo = glr::Renderbuffer::generate(gl).unwrap();
        let rboz = glr::Renderbuffer::generate(gl).unwrap();

        let fb_binder = BinderFramebuffer::bind(&fbo);

        unsafe {
            let rb_binder = glr::BinderRenderbuffer::bind(&rbo);
            gl.renderbuffer_storage(rb_binder.target(), glow::RGBA8, 1, 1);
            gl.framebuffer_renderbuffer(
                fb_binder.target(),
                glow::COLOR_ATTACHMENT0,
                glow::RENDERBUFFER,
                Some(rbo.id()),
            );
            rb_binder.rebind(&rboz);
            gl.renderbuffer_storage(rb_binder.target(), glow::DEPTH_COMPONENT, 1, 1);
            gl.framebuffer_renderbuffer(
                fb_binder.target(),
                glow::DEPTH_ATTACHMENT,
                glow::RENDERBUFFER,
                Some(rboz.id()),
            );

            let multisample = renderbuffer_storage_antialias(
                gl,
                IMG_WIDTH,
                IMG_HEIGHT,
                &fb_binder,
                &[(&rbo, glow::RGBA8), (&rboz, glow::DEPTH_COMPONENT)],
            );
            drop(rb_binder);

            let sz = vec2(IMG_WIDTH as f32, IMG_HEIGHT as f32);
            let (mut trans_scene, _) = default_transformations(
                self.data.ui.trans_scene.obj,
                sz,
                sz,
                self.data.papercraft().options(),
            );
            // Give the thumbnail a nice flare with an angle
            trans_scene.rotation = util_3d::Quaternion::from_axis_angle(
                Vector3::new(1.0, 0.0, 0.0).normalize(),
                Deg(20.0),
            ) * util_3d::Quaternion::from_axis_angle(
                Vector3::new(0.0, 1.0, 0.0).normalize(),
                -Deg(40.0),
            );
            // Render the scene upside down to make the image easier to export
            trans_scene.persp.y.y *= -1.0;
            trans_scene.recompute_obj();

            // we inverted Y but not X, so we are in the mirror universe
            gl.front_face(glow::CW);

            let gl_view = GlView::new(self.data.papercraft(), &self.gl_model, gl).unwrap();

            gl.viewport(0, 0, IMG_WIDTH, IMG_HEIGHT);
            gl.clear_color(0.0, 0.0, 0.0, 0.0);
            gl.clear_depth_f32(1.0);
            gl.clear(glow::COLOR_BUFFER_BIT | glow::DEPTH_BUFFER_BIT);
            render_scene(
                &self.gl_fixs,
                &trans_scene,
                /* view_size */ None,
                /* show_textures */ true,
                &self.gl_model,
                &gl_view,
            );

            // Restore the normal non-mirror universe
            gl.front_face(glow::CCW);

            // Create a non-multisample FBO, if needed, and blit the rendered image
            let (fbo_noaa, rbo_noaa, fb_binder_read);
            if multisample > 0 {
                drop(fb_binder);

                fbo_noaa = glr::Framebuffer::generate(gl).unwrap();
                rbo_noaa = glr::Renderbuffer::generate(gl).unwrap();
                fb_binder_read = BinderReadFramebuffer::bind(&fbo);
                let fb_binder_draw = BinderDrawFramebuffer::bind(&fbo_noaa);
                let rb_binder = BinderRenderbuffer::bind(&rbo_noaa);
                gl.renderbuffer_storage(rb_binder.target(), glow::RGBA8, IMG_WIDTH, IMG_HEIGHT);
                gl.framebuffer_renderbuffer(
                    fb_binder_draw.target(),
                    glow::COLOR_ATTACHMENT0,
                    glow::RENDERBUFFER,
                    Some(rbo_noaa.id()),
                );
                gl.blit_framebuffer(
                    0,
                    0,
                    IMG_WIDTH,
                    IMG_HEIGHT,
                    0,
                    0,
                    IMG_WIDTH,
                    IMG_HEIGHT,
                    glow::COLOR_BUFFER_BIT,
                    glow::NEAREST,
                );
                fb_binder_read.rebind(&fbo_noaa);
            }

            // Read the image
            gl.read_buffer(glow::COLOR_ATTACHMENT0);
            gl.pixel_store_i32(glow::PACK_ALIGNMENT, 1);
            let mut pixbuf = image::RgbaImage::new(IMG_WIDTH as u32, IMG_HEIGHT as u32);
            gl.read_pixels(
                0,
                0,
                IMG_WIDTH,
                IMG_HEIGHT,
                glow::RGBA,
                glow::UNSIGNED_BYTE,
                glow::PixelPackData::Slice(Some(&mut pixbuf)),
            );
            pixbuf
        }
    }

    fn save_as_craft(&self, file_name: &Path, thumbnail: Option<image::RgbaImage>) -> Result<()> {
        let f = std::fs::File::create(file_name)
            .with_context(|| tr!("Error creating file {}", file_name.display()))?;
        let f = std::io::BufWriter::new(f);
        self.data
            .papercraft()
            .save(f, thumbnail)
            .with_context(|| tr!("Error saving file {}", file_name.display()))?;
        Ok(())
    }
    fn import_model(&mut self, file_name: &Path) -> Result<bool> {
        let (papercraft, is_native) = import_model_file(file_name)?;
        self.load_papercraft(papercraft)?;
        self.data.reset_views(self.sz_scene, self.sz_paper);
        if let Some(o) = self.options_opened.as_mut() {
            *o = self.data.papercraft().options().clone();
        }
        self.rebuild = RebuildFlags::all();
        Ok(is_native)
    }
    fn update_obj(&mut self, file_name: &Path) -> Result<()> {
        let (mut new_papercraft, _) = import_model_file(file_name)?;
        new_papercraft.update_from_obj(self.data.papercraft());

        // Preserve the main user visible settings...
        let prev_ui = self.data.ui.clone();
        self.load_papercraft(new_papercraft)?;
        self.rebuild = RebuildFlags::all();
        // ...except the trans_scene.obj
        // that actually depends on the new loaded model.
        let obj = self.data.ui.trans_scene.obj;
        self.data.ui = prev_ui;
        self.data.ui.trans_scene.obj = obj;
        self.data.modified = true;
        Ok(())
    }

    fn export_obj(&self, file_name: &Path) -> Result<()> {
        export_model_file(self.data.papercraft(), file_name)
            .with_context(|| tr!("Error exporting to {}", file_name.display()))?;
        Ok(())
    }

    fn pack_islands(&mut self, alphabetically: bool) {
        let undo = self.data.pack_islands_sorted(alphabetically);
        self.data.push_undo_action(undo);
        self.add_rebuild(RebuildFlags::PAPER | RebuildFlags::SELECTION);
    }

    fn save_backup_on_panic(&self) {
        log::info!("Crashing! trying to backup the current document");
        if !self.data.modified {
            log::info!("backup not needed");
            return;
        }
        let mut dir = std::env::temp_dir();
        dir.push(format!("crashed-{}.craft", std::process::id()));
        log::error!(
            "Papercraft panicked! Saving backup at \"{}\"",
            dir.display()
        );
        if let Err(e) = self.save_as_craft(&dir, None) {
            log::error!("backup failed with {e:?}");
        } else {
            log::error!("backup complete");
        }
    }
    /// Replaces the document, rebuilding the GL objects that belong to it.
    fn load_papercraft(&mut self, papercraft: Papercraft) -> Result<()> {
        self.gl_model = GlModel::new(&papercraft, &self.gl_fixs.gl)?;
        self.gl_view = GlView::new(&papercraft, &self.gl_model, &self.gl_fixs.gl)?;
        self.data = PapercraftContext::new(papercraft);
        Ok(())
    }

    /// Applies the new options to the document and updates the option-derived
    /// GL objects.
    fn set_papercraft_options(&mut self, options: PaperOptions, push_undo_action: bool) {
        let old_options = self.data.set_papercraft_options(options, push_undo_action);
        let new_options = self.data.papercraft().options();
        self.gl_model.set_options(new_options);
        self.gl_view.set_options(&old_options, new_options);
    }

    /// Prepares the document and rebuilds the GL objects for a render.
    fn prepare_render(&mut self, ui: &mut egui::Ui, rebuild: RebuildFlags) {
        self.data.prepare_render(rebuild);

        let inputs = self.data.render_inputs();
        if rebuild.contains(RebuildFlags::PAGES) {
            self.gl_view.pages_rebuild(&inputs);
        }
        if rebuild.contains(RebuildFlags::PAPER) {
            let text_helper = TextHelper { ui };
            self.gl_view.paper_rebuild(
                &inputs,
                text_helper,
                rebuild.contains(RebuildFlags::SHOW_TEXTS),
            );
        }
        if rebuild.contains(RebuildFlags::SELECTION) {
            self.gl_view.selection_rebuild(&inputs);
        }
        if rebuild.intersects(RebuildFlags::SCENE_EDGE | RebuildFlags::SELECTION) {
            self.gl_view.scene_edge_rebuild(&inputs, &self.gl_model);
        }
    }

    fn open_confirmation_dialog_egui(&mut self, title: &str, message: &str, action: MenuAction) {
        self.confirmable_action = Some(ConfirmableAction {
            title: title.to_owned(),
            message: message.to_owned(),
            action,
        });
    }

    // Clicking Ok in a confirmable_action may trigget a MenuAction
    fn build_confirm_message_egui(&mut self, ui: &egui::Ui, menu_action: &mut Option<MenuAction>) {
        if let Some(action) = self.confirmable_action.take() {
            let reply = do_modal_dialog_egui(
                ui,
                &action.title,
                "Confirm",
                &action.message,
                Some(&tr!("Cancel")),
                Some(&tr!("Continue")),
            );
            match reply {
                ModalResult::Closed(true) => *menu_action = Some(action.action),
                ModalResult::Closed(false) => (),
                _ => self.confirmable_action = Some(action),
            }
        }
    }

    fn run_menu_action_egui(&mut self, menu_action: MenuAction) {
        // Preprocess the action:
        let menu_action = match (menu_action, &self.file_name) {
            // a Save without a default file name is converted into a SaveAs
            (MenuAction::Save, None) => MenuAction::SaveAs,
            (action, _) => action,
        };

        match menu_action {
            MenuAction::Open(WithConfirm::Requested) => {
                self.open_confirmation_dialog_egui(
                    &tr!("Load model"),
                    &tr!("The model has not been saved, continue anyway?"),
                    MenuAction::Open(WithConfirm::Confirmed),
                );
            }
            MenuAction::Open(WithConfirm::Confirmed) => {
                let mut chooser = filechooser::FileChooser::new();
                let _ = chooser.set_path(&self.last_path);
                chooser
                    .add_flags(filechooser::Flags::SHOW_READ_ONLY | filechooser::Flags::MUST_EXIST);
                chooser.add_filter(filters::craft());
                chooser.add_filter(filters::all_files());
                self.file_dialog = Some(FileDialog::new(
                    chooser,
                    tr!("Open..."),
                    FileAction::OpenCraft,
                ));
            }
            MenuAction::Save => {
                // file_name can't be None, filtered before
                if let Some(f) = &self.file_name {
                    self.file_operation = Some(FileOperation::new(FileAction::SaveAsCraft, f));
                }
            }
            MenuAction::SaveAs => {
                let mut chooser = filechooser::FileChooser::new();
                let _ = chooser.set_path(&self.last_path);
                chooser.add_filter(filters::craft());
                chooser.add_filter(filters::all_files());
                self.file_dialog = Some(FileDialog::new(
                    chooser,
                    tr!("Save as..."),
                    FileAction::SaveAsCraft,
                ));
            }
            MenuAction::ImportModel(WithConfirm::Requested) => {
                self.open_confirmation_dialog_egui(
                    &tr!("Import model"),
                    &tr!("The model has not been saved, continue anyway?"),
                    MenuAction::ImportModel(WithConfirm::Confirmed),
                );
            }
            MenuAction::ImportModel(WithConfirm::Confirmed) => {
                let mut chooser = filechooser::FileChooser::new();
                let _ = chooser.set_path(&self.last_path);
                chooser.add_flags(filechooser::Flags::MUST_EXIST);
                chooser.add_filter(filters::all_models());
                chooser.add_filter(filters::wavefront());
                chooser.add_filter(filters::pepakura());
                chooser.add_filter(filters::stl());
                chooser.add_filter(filters::gltf());
                chooser.add_filter(filters::all_files());
                self.file_dialog = Some(FileDialog::new(
                    chooser,
                    tr!("Import model..."),
                    FileAction::ImportModel,
                ));
            }
            MenuAction::UpdateModel(WithConfirm::Requested) => {
                self.open_confirmation_dialog_egui(
                    &tr!("Update model"),
                    &tr!("This model is not saved and this operation cannot be undone.\nContinue anyway?"),
                    MenuAction::UpdateModel(WithConfirm::Confirmed),
                );
            }
            MenuAction::UpdateModel(WithConfirm::Confirmed) => {
                let mut chooser = filechooser::FileChooser::new();
                let _ = chooser.set_path(&self.last_path);
                chooser.add_flags(filechooser::Flags::MUST_EXIST);
                chooser.add_filter(filters::all_models());
                chooser.add_filter(filters::wavefront());
                chooser.add_filter(filters::pepakura());
                chooser.add_filter(filters::stl());
                chooser.add_filter(filters::gltf());
                chooser.add_filter(filters::all_files());
                self.file_dialog = Some(FileDialog::new(
                    chooser,
                    tr!("Update with new model..."),
                    FileAction::UpdateObj,
                ));
            }
            MenuAction::ExportObj => {
                let mut chooser = filechooser::FileChooser::new();
                let _ = chooser.set_path(&self.last_path);
                chooser.add_filter(filters::gltf());
                chooser.add_filter(filters::wavefront());
                chooser.add_filter(filters::all_files());
                self.file_dialog = Some(FileDialog::new(
                    chooser,
                    tr!("Export model..."),
                    FileAction::ExportObj,
                ));
            }
            MenuAction::GeneratePrintable => {
                use std::ffi::OsStr;

                let (last_path, last_file) = if self.last_export.as_os_str().is_empty() {
                    (self.last_path.as_path(), OsStr::new(""))
                } else {
                    let last_path = self.last_export.parent().unwrap_or_else(|| Path::new(""));
                    let last_file = self.last_export.file_name().unwrap_or_default();
                    (last_path, last_file)
                };
                let mut chooser = filechooser::FileChooser::new();
                let _ = chooser.set_path(last_path);
                chooser.set_file_name(last_file);
                chooser.add_filter(filters::pdf());
                chooser.add_filter(filters::svg());
                chooser.add_filter(filters::svg_multipage());
                chooser.add_filter(filters::png());
                chooser.add_filter(filters::all_files());
                if let Some(f) = self.last_export_filter {
                    chooser.set_active_filter(f);
                }
                self.file_dialog = Some(FileDialog::new(
                    chooser,
                    tr!("Generate Printable..."),
                    FileAction::GeneratePrintable,
                ));
            }
            MenuAction::ToggleDocProperties { ignore_changes } => {
                match &self.options_opened {
                    // Open properties
                    None => {
                        self.options_opened = Some(self.data.papercraft().options().clone());
                    }
                    // Selecting the menu discards the changes, as if Cancel is pressed.
                    // The hotkey closes the options only if nothing was changed, else you
                    // should press Ok or Cancel.
                    Some(op) if ignore_changes || op == self.data.papercraft().options() => {
                        self.options_opened = None;
                    }
                    // keep as is
                    _ => {}
                }
            }
            MenuAction::Quit(confirm) => {
                // This is handled elsewhere
                self.quit_requested = Some(confirm);
            }
            MenuAction::ToggleSettings => {
                self.config_opened = match self.config_opened {
                    Some(_) => None,
                    None => Some(self.config.clone()),
                };
            }
            MenuAction::ResetViews => {
                self.data.reset_views(self.sz_scene, self.sz_paper);
                self.add_rebuild(RebuildFlags::PAPER_REDRAW | RebuildFlags::SCENE_REDRAW);
            }
            MenuAction::MoveLabels(direction) => {
                //move islands down: towards A, up: towards Z+
                //move islands to front: A, back: Z+
                let undo = self.data.move_selected_islands(direction);
                if !undo.is_empty() {
                    self.data.push_undo_action(undo);
                    self.add_rebuild(
                        RebuildFlags::PAPER | RebuildFlags::ISLANDS | RebuildFlags::SHOW_TEXTS,
                    );
                }
            }
            MenuAction::ReorderLabels => {
                let undo = self.data.reorder_islands();
                if !undo.is_empty() {
                    self.data.push_undo_action(undo);
                    self.add_rebuild(
                        RebuildFlags::PAPER | RebuildFlags::ISLANDS | RebuildFlags::SHOW_TEXTS,
                    );
                }
            }
            MenuAction::Undo => {
                match self.data.undo_action() {
                    UndoResult::Model => {
                        self.add_rebuild(RebuildFlags::all());
                    }
                    UndoResult::ModelAndOptions(options) => {
                        // If the "Options" window is opened, just overwrite the values
                        if let Some(o) = self.options_opened.as_mut() {
                            *o = self.data.papercraft().options().clone();
                        }
                        self.options_applied = Some((options, false));
                    }
                    UndoResult::False => {}
                }
            }
            MenuAction::RepackIslands { alphabetically } => {
                self.pack_islands(alphabetically);
            }
            MenuAction::ToggleViewSetting(ViewSetting::ShowTextures) => {
                self.data.ui.show_textures ^= true;
                self.add_rebuild(RebuildFlags::PAPER_REDRAW | RebuildFlags::SCENE_REDRAW);
            }
            MenuAction::ToggleViewSetting(ViewSetting::Show3dLines) => {
                self.data.ui.show_3d_lines ^= true;
                self.add_rebuild(RebuildFlags::SCENE_REDRAW | RebuildFlags::SCENE_EDGE);
            }
            MenuAction::ToggleViewSetting(ViewSetting::ShowFlaps) => {
                self.data.ui.show_flaps ^= true;
                self.add_rebuild(RebuildFlags::PAPER);
            }
            MenuAction::ToggleViewSetting(ViewSetting::XraySelection) => {
                self.data.ui.xray_selection ^= true;
                self.add_rebuild(RebuildFlags::SELECTION);
            }
            MenuAction::ToggleViewSetting(ViewSetting::ShowTexts) => {
                self.data.ui.show_texts ^= true;
                self.add_rebuild(RebuildFlags::PAPER_REDRAW);
                if self.data.ui.show_texts {
                    self.add_rebuild(RebuildFlags::ISLANDS | RebuildFlags::PAPER);
                }
            }
            MenuAction::ToggleViewSetting(ViewSetting::DrawPaper) => {
                self.data.ui.draw_paper ^= true;
                self.add_rebuild(RebuildFlags::PAPER_REDRAW);
            }
            MenuAction::ToggleViewSetting(ViewSetting::HighlightOverlaps) => {
                self.data.ui.highlight_overlaps ^= true;
                self.add_rebuild(RebuildFlags::PAPER_REDRAW);
            }
        }
    }
}

fn render_scene(
    gl_fixs: &GlFixedObjects,
    trans_scene: &Transformation3D,
    view_size: Option<Vector2>,
    show_textures: bool,
    gl_model: &GlModel,
    gl_view: &GlView,
) {
    let gl = &gl_fixs.gl;

    let light0 = Vector3::new(-0.5, -0.4, -0.8).normalize() * 0.55;
    let light1 = Vector3::new(0.8, 0.2, 0.4).normalize() * 0.25;

    let mut u = Uniforms3D {
        m: trans_scene.persp * trans_scene.view,
        mnormal: trans_scene.mnormal, // should be transpose of inverse
        lights: [light0, light1],
        tex: 0,
        texturize: 0,
    };
    let uline = view_size.map(|view_size| Uniforms3DLine { view_size });
    unsafe {
        gl.enable(glow::BLEND);
        gl.enable(glow::DEPTH_TEST);
        gl.depth_func(glow::LEQUAL);
        gl.blend_func_separate(
            glow::SRC_ALPHA,
            glow::ONE_MINUS_SRC_ALPHA,
            glow::ONE,
            glow::ONE_MINUS_SRC_ALPHA,
        );

        gl.bind_vertex_array(Some(gl_fixs.vao.id()));
        if show_textures && let Some(tex) = &gl_model.textures {
            gl.active_texture(glow::TEXTURE0);
            gl.bind_texture(glow::TEXTURE_2D_ARRAY, Some(tex.id()));
            u.texturize = 1;
        }

        gl_fixs.prg_scene_solid.draw(
            &u,
            (&gl_model.vertices, &gl_view.vertices_sel),
            glow::TRIANGLES,
        );

        if view_size.is_some() {
            gl_fixs.prg_scene_line.draw(
                (&u, &uline),
                (
                    &gl_model.scene_vertices_edge,
                    &gl_view.scene_vertices_edge_status,
                ),
                glow::TRIANGLES,
            );
        }

        gl.bind_vertex_array(None);
    }
}

fn render_paper(
    gl_fixs: &GlFixedObjects,
    imgui: Option<&imgui::RawContext>,
    ui: &UiSettings,
    options: &PaperOptions,
    gl_model: &GlModel,
    gl_view: &GlView,
) {
    let gl = &gl_fixs.gl;

    let mut u = Uniforms2D {
        m: ui.trans_paper.ortho * ui.trans_paper.mx,
        tex: 0,
        texturize: 0,
        notex_color: Rgba::new(0.75, 0.75, 0.75, 1.0),
    };

    unsafe {
        if ui.draw_paper {
            let bg = options.paper_bg_color.0;
            gl.clear_color(bg.r, bg.g, bg.b, bg.a);
            // Out-of-paper area counts as a big imaginary piece, for overlapping purposes.
            // The stencil starts with 1 and is reduced to 0 when drawing the pages.
            gl.clear_stencil(1);
        } else {
            let bg = options.paper_color.0;
            gl.clear_color(bg.r, bg.g, bg.b, bg.a);
            // If pages are not drawn, then out-of-paper doesn't count as an overlap.
            // The stencil starts with 0 directly
            gl.clear_stencil(0);
        }
        gl.stencil_mask(0xff);
        gl.stencil_func(glow::ALWAYS, 0, 0);
        gl.disable(glow::STENCIL_TEST);

        gl.clear(glow::COLOR_BUFFER_BIT | glow::STENCIL_BUFFER_BIT);

        gl.enable(glow::BLEND);
        gl.blend_func_separate(
            glow::SRC_ALPHA,
            glow::ONE_MINUS_SRC_ALPHA,
            glow::ONE,
            glow::ONE_MINUS_SRC_ALPHA,
        );

        gl.bind_vertex_array(Some(gl_fixs.vao.id()));
        if let (Some(tex), true) = (&gl_model.textures, ui.show_textures) {
            gl.active_texture(glow::TEXTURE0);
            gl.bind_texture(glow::TEXTURE_2D_ARRAY, Some(tex.id()));
            u.texturize = 1;
        }

        // The paper
        if ui.draw_paper {
            gl.enable(glow::STENCIL_TEST);
            gl.stencil_op(glow::KEEP, glow::KEEP, glow::ZERO);

            gl_fixs
                .prg_paper_solid
                .draw(&u, &gl_view.paper_vertices_page, glow::TRIANGLES);

            gl.disable(glow::STENCIL_TEST);

            gl_fixs
                .prg_paper_line
                .draw(&u, &gl_view.paper_vertices_margin, glow::TRIANGLES);
        }

        // Line Flaps
        if ui.show_flaps {
            gl_fixs
                .prg_paper_line
                .draw(&u, &gl_view.paper_vertices_flap_edge, glow::TRIANGLES);
        }

        gl.enable(glow::STENCIL_TEST);
        gl.stencil_op(glow::KEEP, glow::KEEP, glow::INCR);

        // Solid Flaps
        if ui.show_flaps {
            gl_fixs
                .prg_paper_solid
                .draw(&u, &gl_view.paper_vertices_flap, glow::TRIANGLES);
        }
        gl.disable(glow::STENCIL_TEST);

        // Borders
        gl_fixs
            .prg_paper_line
            .draw(&u, &gl_view.paper_vertices_edge_cut, glow::TRIANGLES);

        gl.enable(glow::STENCIL_TEST);

        // Textured faces
        gl_fixs.prg_paper_solid.draw(
            &u,
            (
                &gl_model.vertices,
                &gl_view.vertices_sel,
                &gl_view.paper_vertices,
            ),
            glow::TRIANGLES,
        );

        gl.disable(glow::STENCIL_TEST);

        // Shadow Flaps
        u.texturize = 0;
        if ui.show_flaps {
            u.notex_color = Rgba::new(0.0, 0.0, 0.0, 0.0);
            gl_fixs
                .prg_paper_solid
                .draw(&u, &gl_view.paper_vertices_shadow_flap, glow::TRIANGLES);
            u.notex_color = Rgba::new(0.75, 0.75, 0.75, 1.0);
        }

        // Creases
        gl.active_texture(glow::TEXTURE1);
        gl.bind_texture(glow::TEXTURE_1D, Some(gl_view.tex_fold_mountain.id()));

        gl.active_texture(glow::TEXTURE0);
        gl.bind_texture(glow::TEXTURE_1D, Some(gl_view.tex_fold_valley.id()));
        gl_fixs.prg_paper_line_dash.draw(
            (&u, &Uniforms2DDash { tex_2: 1 }),
            (
                &gl_view.paper_vertices_edge_crease,
                &gl_view.paper_vertices_edge_kind,
            ),
            glow::TRIANGLES,
        );

        // Selected edge
        if !gl_view.paper_vertices_edge_sel.is_empty() {
            gl_fixs
                .prg_paper_line
                .draw(&u, &gl_view.paper_vertices_edge_sel, glow::TRIANGLES);
        }

        // Draw the highlight overlap if "1 < STENCIL"
        gl.enable(glow::STENCIL_TEST);
        gl.stencil_op(glow::KEEP, glow::KEEP, glow::KEEP);

        if ui.highlight_overlaps {
            // Draw the overlapped highlight if "1 < STENCIL"
            let uq = UniformQuad {
                color: options.paper_highlight_color.to_rgba(),
            };
            gl.stencil_func(glow::LESS, 1, 0xff);
            gl_fixs
                .prg_quad
                .draw(&uq, glr::NilVertexAttrib(3), glow::TRIANGLES);

            // Draw the highlight dim if "1 >= STENCIL"
            let uq = UniformQuad {
                color: Rgba::new(1.0, 1.0, 1.0, 0.9),
            };
            gl.stencil_func(glow::GEQUAL, 1, 0xff);
            gl_fixs
                .prg_quad
                .draw(&uq, glr::NilVertexAttrib(3), glow::TRIANGLES);
        } else {
            // If highlight is disabled draw the overlaps anyway, but dimmer, or else it would be invisible
            let mut color = options.paper_highlight_color.to_rgba();
            color.a /= 2.0;
            let uq = UniformQuad { color };
            gl.stencil_func(glow::LESS, 1, 0xff);
            gl_fixs
                .prg_quad
                .draw(&uq, glr::NilVertexAttrib(3), glow::TRIANGLES);
        }

        gl.disable(glow::STENCIL_TEST);

        let font_tex = *gl_fixs.font_tex.lock().unwrap();
        // Draw the texts
        if let Some(font_tex) = font_tex {
            if ui.show_texts {
                gl.active_texture(glow::TEXTURE0);
                for (_ut, pt) in &gl_view.paper_text {
                    gl.bind_texture(glow::TEXTURE_2D, Some(font_tex));
                    gl_fixs.prg_text.draw(&u, pt, glow::TRIANGLES);
                }
            }
        }
    }
}

#[derive(Debug)]
struct Canvas3dStatus {
    mouse_pos: Vector2,
    // When a dragging action, the position of the first click
    mouse_pos_on_drag: Vector2,
    action: Canvas3dAction,
    last_click: Instant,
}

impl Default for Canvas3dStatus {
    fn default() -> Self {
        Self {
            mouse_pos: Vector2::zero(),
            mouse_pos_on_drag: Vector2::zero(),
            action: Canvas3dAction::None,
            last_click: Instant::now(),
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Canvas3dAction {
    // The mouse is nowhere to be seen.
    None,
    // The mouse is moved over the canvas without pressing buttons
    Hovering,
    // A button has just been clicked
    Clicked(MouseButton),
    // A button is held pressed, but without moving
    Pressed(MouseButton),
    // A pressed button has been released
    Released(MouseButton),
    // A button has just been double-clicked, this replaces the second Clicked.
    DoubleClicked(MouseButton),
    // The mouse is being dragged while a button is pressed, it is converted from a Pressed.
    Dragging(MouseButton),
    // The Drag has ended (Released is not generated)
    DragEnd(MouseButton),
}

fn premultiply_image(img: &mut image::RgbaImage) {
    for p in img.pixels_mut() {
        let a = u32::from(p.0[3]);
        for i in &mut p.0[0..3] {
            *i = (u32::from(*i) * a / 255) as u8;
        }
    }
}

fn demultiply_image(img: &mut image::RgbaImage) {
    use std::num::{NonZeroU8, NonZeroU32};

    for p in img.pixels_mut() {
        let Some(a) = NonZeroU8::new(p.0[3]) else {
            // If alpha is 0 we don't know the real color (divide by zero).
            // Common wisdom says to use transparent black, that is (0, 0, 0, 0), but that
            // may cause dark fringes around edges in some viewers (I suspect they do some blurring or rescaling or something)
            // and the transparent black gets mixed with non-transparent-non-black pixels.
            // Since background paper is almost always white, using a white transparent would cause white fringes instead, that are much less noticeable, in general.
            // If they still annoy you, don't use PDFs for images!
            p.0 = [255, 255, 255, 0];
            continue;
        };
        let a = NonZeroU32::from(a);
        for i in &mut p.0[0..3] {
            *i = (u32::from(*i) * 255 / a).clamp(0, 255) as u8;
        }
    }
}

fn load_image_from_memory(data: &[u8], premultiply: bool) -> Result<image::RgbaImage> {
    let image = image::load_from_memory_with_format(data, image::ImageFormat::Png)?;
    let mut image = image.into_rgba8();
    if premultiply {
        premultiply_image(&mut image);
    }
    Ok(image)
}

fn center_button(ui: &Ui, s: String, id: &str, w: f32) -> bool {
    let ss = ui.calc_text_size(&s);
    let pad_x = ui.style().FramePadding.x;
    let mut pos = ui.get_cursor_screen_pos();
    pos.x += (w - ss.x) / 2.0 - pad_x;
    ui.set_cursor_screen_pos(pos);
    ui.button(lbl_id(s, id))
}

fn same_line_align(ui: &Ui, start: f32, x: f32) {
    ui.same_line();
    let p1 = ui.get_cursor_screen_pos();
    ui.set_cursor_screen_pos(vec2(p1.x.max(start + x), p1.y));
}

fn build_color(
    ui: &Ui,
    color: &mut Color,
    label: &str,
    label_len: f32,
    id: &str,
    extra_flags: ColorEditFlags,
) {
    let x0 = ui.get_cursor_screen_pos().x;
    ui.align_text_to_frame_padding();
    ui.text(label);
    same_line_align(ui, x0, label_len);
    ui.color_edit_4_config(lbl_id("", id), color)
        .flags(ColorEditFlags::NoInputs | ColorEditFlags::NoLabel | extra_flags)
        .build();
}

fn build_length(
    ui: &Ui,
    value: &mut f32,
    label: &str,
    units: &str,
    label_len: f32,
    value_len: f32,
    id: &str,
) {
    let x0 = ui.get_cursor_screen_pos().x;
    ui.align_text_to_frame_padding();
    ui.text(label);
    same_line_align(ui, x0, label_len);
    ui.set_next_item_width(value_len);
    ui.input_float_config(lbl_id(units, id), value)
        .display_format(imgui::FloatFormat::G)
        .build();
}

fn build_line_config(
    ui: &Ui,
    line: &mut LineConfig,
    label: &str,
    units: &str,
    label_len: f32,
    value_len: f32,
    id: &str,
) {
    build_color(
        ui,
        &mut line.color,
        label,
        label_len,
        &format!("{id}_c"),
        ColorEditFlags::empty(),
    );
    ui.same_line();
    ui.set_next_item_width(value_len);
    ui.input_float_config(lbl_id(units, format!("{id}_m")), &mut line.thick)
        .display_format(imgui::FloatFormat::G)
        .build();
    line.thick = line.thick.max(0.0);
}

pub fn cut_to_contour(mut cuts: Vec<(Vector2, Vector2)>) -> Vec<Vector2> {
    // Order the vertices in a closed loop
    let mut res = Vec::with_capacity(cuts.len());
    while let Some(mut p) = cuts.pop() {
        res.push(p.0);
        while let Some((next, _)) = cuts
            .iter()
            .enumerate()
            .map(|(idx, (v0, _))| (idx, v0.distance2(p.1)))
            .min_by_key(|(_, a)| TotalF32(*a))
        {
            p = cuts.swap_remove(next);
            res.push(p.0);
        }
        // the last point should connect to the first
    }
    res
}

enum TextAlign {
    Near,
    Center,
    Far,
}

struct PrintableText {
    size: f32,
    pos: Vector2,
    angle: Rad<f32>,
    align: TextAlign,
    text: String,
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[inline(never)]
unsafe fn install_crash_backup(
    event_loop: winit::event_loop::EventLoopProxy<easy_imgui_window::AppEvent<Box<GlobalContext>>>,
) {
    // This is quite unsafe, maybe even UB, but we are crashing anyway, and we are trying to save
    // the user's data, what's the worst that could happen?
    use signal_hook::consts::signal::*;
    use signal_hook::iterator::Signals;
    std::thread::spawn(move || {
        let sigs = vec![SIGHUP, SIGINT, SIGTERM];
        let Ok(mut signals) = Signals::new(sigs) else {
            return;
        };
        let signal = signals.into_iter().next().unwrap();
        log::error!(
            "Got signal {}",
            signal_hook::low_level::signal_name(signal).unwrap_or(&signal.to_string())
        );

        // Lock the main loop
        if event_loop.send_user(MainLoopEvent::Crash).is_ok() {
            let ctx = unsafe { &*CTX.load(std::sync::atomic::Ordering::Acquire) };
            ctx.save_backup_on_panic();
            std::process::abort();
        }
    });
}

// In a non-POSIX (Windows) system, there is no signal hook.
// The actual type of the argument doesn't matter, so make it generic to avoid having to keep it
// synchronized with the one above.
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
unsafe fn install_crash_backup<T>(_: T) {}

//impl imgui::UiBuilder for Box<GlobalContext> {
impl GlobalContext {
    fn build_fonts(&mut self, atlas: &mut imgui::FontAtlas) {
        self.add_rebuild(RebuildFlags::all());

        self.font_default = atlas.add_font(imgui::FontInfo::new(MPLUS_TTF));
        self.font_default_size = 18.0;
        self.font_big_size = 28.0;
        self.font_small_size = 12.0;
        let options = self.data.papercraft().options();

        // Nominal size for the font used by the renderer. It is scaled with the output resolution.
        self.font_render_size =
            (4.0 * options.edge_id_font_size * options.resolution as f32 / 72.0).round();

        self.logo_rect = atlas.add_custom_rect([LOGO_IMG.width(), LOGO_IMG.height()], |img| {
            img.copy_from(&*LOGO_IMG, 0, 0).unwrap();
        });

        // Each image is 48x48
        const W: u32 = 48;
        const H: u32 = 48;
        self.icons_rect[0] = atlas.add_custom_rect([W, H], |img| {
            img.copy_from(&*ICONS_IMG.view(0, 0, W, H), 0, 0).unwrap();
        });
        self.icons_rect[1] = atlas.add_custom_rect([W, H], |img| {
            img.copy_from(&*ICONS_IMG.view(W, 0, W, H), 0, 0).unwrap();
        });
        self.icons_rect[2] = atlas.add_custom_rect([W, H], |img| {
            img.copy_from(&*ICONS_IMG.view(0, H, W, H), 0, 0).unwrap();
        });
    }
}
impl imgui::UiBuilder for Box<GlobalContext> {
    fn do_ui(&mut self, ui: &Ui) {
        //ui.show_demo_window(None);
        ui.set_next_window_pos(vec2(0.0, 0.0), imgui::Cond::Always, vec2(0.0, 0.0));
        let vw = ui.get_main_viewport();
        let sz = vw.size(); //&ui.get_content_region_avail();
        ui.set_next_window_size(sz, imgui::Cond::Always);
        ui.window_config(lbl("papercraft"))
            .flags(
                imgui::WindowFlags::NoDecoration
                    | imgui::WindowFlags::NoResize
                    | imgui::WindowFlags::MenuBar
                    | imgui::WindowFlags::NoBringToFrontOnFocus
                    | imgui::WindowFlags::NoNav,
            )
            .push_for_begin((
                (
                    imgui::StyleVar::WindowPadding,
                    imgui::StyleValue::Vec2([0.0, 0.0].into()),
                ),
                (imgui::StyleVar::WindowRounding, imgui::StyleValue::F32(0.0)),
            ))
            .with(|| {
                let menu_action = self.build_ui(ui);
                if let Some(menu_action) = menu_action {
                    self.run_menu_action(ui, menu_action);
                }
            });

        // Check if the atlas textures are still valid.
        // TODO
        /*
        let text_ok = self
            .gl_view
            .paper_text
            .iter()
            .all(|&(ut, _)| ui.io().font_atlas().check_texture_unique_id(ut));
        if !text_ok {
            // If not, rebuild the texts, paper that contains the texts.
            self.rebuild |= RebuildFlags::PAPER;
        }
        */

        if self.data.ui.show_texts {
            // SHOW_TEXTS is handled a bit differently.
            self.rebuild |= RebuildFlags::SHOW_TEXTS;
        }

        //self.prepare_render(UiAlt::ImGui(ui), self.rebuild);
    }

    fn pre_render(&mut self, imgui: &mut imgui::CurrentContext<'_>) {
        if self.rebuild.intersects(RebuildFlags::ANY_REDRAW_SCENE) {
            if self.rebuild.contains(RebuildFlags::SCENE_FBO) {
                let fbo = BinderFramebuffer::bind(&self.gl_fixs.fbo_scene);
                renderbuffer_storage_antialias(
                    &self.gl_fixs.gl,
                    self.sz_scene.x as i32,
                    self.sz_scene.y as i32,
                    &fbo,
                    &[
                        (&self.gl_fixs.rbo_scene_color, glow::RGBA8),
                        (&self.gl_fixs.rbo_scene_depth, glow::DEPTH_COMPONENT),
                    ],
                );
            }
            let vp = glr::PushViewport::new(&self.gl_fixs.gl);
            let _fb_binder = BinderFramebuffer::bind(&self.gl_fixs.fbo_scene);
            vp.viewport(0, 0, self.sz_scene.x as i32, self.sz_scene.y as i32);
            unsafe {
                let bg = self.data.papercraft().options().scene_bg_color.0;
                self.gl_fixs.gl.clear_color(bg.r, bg.g, bg.b, bg.a);
                self.gl_fixs.gl.clear_depth_f32(1.0);
                self.gl_fixs
                    .gl
                    .clear(glow::COLOR_BUFFER_BIT | glow::DEPTH_BUFFER_BIT);
            }
            let scale = imgui.io().display_scale();
            render_scene(
                &self.gl_fixs,
                &self.data.ui.trans_scene,
                Some(self.sz_scene / (2.0 * scale)),
                self.data.ui.show_textures,
                &self.gl_model,
                &self.gl_view,
            );
        }

        if self.rebuild.intersects(RebuildFlags::ANY_REDRAW_PAPER) {
            if self.rebuild.contains(RebuildFlags::PAPER_FBO) {
                let fbo = BinderFramebuffer::bind(&self.gl_fixs.fbo_paper);
                renderbuffer_storage_antialias(
                    &self.gl_fixs.gl,
                    self.sz_paper.x as i32,
                    self.sz_paper.y as i32,
                    &fbo,
                    &[
                        (&self.gl_fixs.rbo_paper_color, glow::RGBA8),
                        (&self.gl_fixs.rbo_paper_stencil, glow::STENCIL_INDEX),
                    ],
                );
            }
            let vp = glr::PushViewport::new(&self.gl_fixs.gl);
            let _fb_binder = BinderFramebuffer::bind(&self.gl_fixs.fbo_paper);
            vp.viewport(0, 0, self.sz_paper.x as i32, self.sz_paper.y as i32);
            render_paper(
                &self.gl_fixs,
                Some(imgui),
                &self.data.ui,
                self.data.papercraft().options(),
                &self.gl_model,
                &self.gl_view,
            );
        }
        self.rebuild = RebuildFlags::empty();
    }
}

/// Computes the `PrintableText` for an island.
/// The `contour` can be provided as an optimization.
fn printable_island_name(
    papercraft: &Papercraft,
    i_island: IslandKey,
    args: &PaperDrawFaceArgs,
    extra: &PaperDrawFaceArgsExtra,
) -> PrintableText {
    let options = papercraft.options();
    let edge_id_font_size = options.edge_id_font_size * 25.4 / 72.0; // pt to mm
    let island = papercraft.island_by_key(i_island).unwrap();

    let pos = match options.edge_id_position {
        // On top (None should not happen)
        EdgeIdPosition::None | EdgeIdPosition::Outside => {
            let mut top = vec2(f32::MAX, f32::MAX);
            let perimeter = papercraft.island_perimeter(i_island);
            for peri in perimeter.iter() {
                args.lines_by_cut_info(
                    extra.cut_info().unwrap(),
                    peri.i_edge(),
                    peri.face_sign(),
                    |p0, _| {
                        if p0.y < top.y {
                            top = p0;
                        }
                    },
                );
            }
            top - vec2(0.0, edge_id_font_size)
        }
        // In the middle
        EdgeIdPosition::Inside => {
            let (flat_face, total_area) = papercraft.get_biggest_flat_face(island);
            // Compute the center of mass of the flat-face, that will be the
            // weighted mean of the centers of masses of each single face.
            let center: Vector2 = flat_face
                .iter()
                .map(|(i_face, area)| {
                    let vv: Vector2 = args.vertices_for_face(*i_face).into_iter().sum();
                    vv * *area
                })
                .sum();
            // Don't forget to divide the center of each triangle by 3!
            let center = center / total_area / 3.0;
            center + vec2(0.0, edge_id_font_size)
        }
    };
    PrintableText {
        size: 2.0 * edge_id_font_size,
        pos,
        angle: Rad(0.0),
        align: TextAlign::Center,
        text: String::from(island.name()),
    }
}

enum UiAlt<'a> {
    ImGui(&'a Ui),
    Egui(&'a mut egui::Ui),
}

struct TextHelper<'a> {
    // For now we (ab)use the egui font atlas
    ui: &'a mut egui::Ui,
}

impl TextHelper<'_> {
    fn make_text(&mut self, pt: &PrintableText, vs: &mut Vec<((), Vec<util_gl::MVertexText>)>) {
        let ttf = &*MPLUS_FONT_TTF;

        let ui = &mut *self.ui;

        let tex_font_size = 128.0;
        let font_id = egui::FontId::new(tex_font_size, egui::FontFamily::Proportional);

        let tex_res = ui
            .tex_manager()
            .read()
            .meta(egui::TextureId::default())
            .unwrap()
            .resolution;

        let font_scale = ttf.scaler(pt.size);
        let tex_scale = ttf.scaler(tex_font_size);
        // x is the advance in tex coordinates
        let mut x = 0.0;
        let liga_source = ttf_subset::LigatureSource::default();
        let width = || font_scale.scale(ttf_subset::measure_text(&pt.text, ttf, liga_source));
        // x_offset is the horizontal position in mm
        let x_offset = match pt.align {
            TextAlign::Near => 0.0,
            TextAlign::Center => -width() / 2.0,
            TextAlign::Far => -width(),
        };

        let matrix =
            // Position of the whole text
            Matrix3::from_translation(pt.pos)
            // Rotation of the whole text
            * Matrix3::from(cgmath::Matrix2::from_angle(pt.angle))
            // Alignment of the text
            * Matrix3::from_translation(vec2(x_offset, 0.0))
            // The quads use atlas_font metrics, convert to proper font size
            * Matrix3::from_scale(font_scale.factor() / tex_scale.factor())
            ;

        let glyphs = ttf_subset::encode_glyphs(&pt.text, ttf, liga_source, None);
        let mut prev_glyph_id = None;
        for glyph_id in glyphs {
            let c = match ttf.unmap_glyph(glyph_id) {
                Some(ttf_subset::Char(c)) => c,
                None => continue,
                /* {
                    let custom_c = self.font_glyph_inv_map.unmap_glyph(glyph_id);
                    let ff = ui.get_font(self.font_id);
                    ff.add_remap_codepoint_to_glyph(
                        char::from_u32(u32::from(custom_c)).unwrap(),
                        0,
                        glyph_id.0 as i32,
                    );
                    custom_c
                } */
            };
            let glyph = find_glyph(ui, char::try_from(c as u32).unwrap(), &font_id);
            if let Some(kern) = prev_glyph_id.and_then(|prev| ttf.kerning(prev, glyph_id)) {
                x += tex_scale.scale(kern);
            }
            // This adjusts the baselline and the x-lead
            let p0 = glyph.uv_rect.offset;
            let p1 = p0 + glyph.uv_rect.size;
            let uv0 = glyph.uv_rect.min;
            let uv1 = glyph.uv_rect.max;
            let mut p0 = vec2(p0.x, p0.y);
            let mut p1 = vec2(p1.x, p1.y);
            let uv0 = vec2(
                uv0[0] as f32 / tex_res[0] as f32,
                uv0[1] as f32 / tex_res[1] as f32,
            );
            let uv1 = vec2(
                uv1[0] as f32 / tex_res[0] as f32,
                uv1[1] as f32 / tex_res[1] as f32,
            );
            p0.x += x;
            p1.x += x;

            let mut vertices = [
                util_gl::MVertexText { pos: p0, uv: uv0 },
                util_gl::MVertexText {
                    pos: vec2(p1.x, p0.y),
                    uv: vec2(uv1.x, uv0.y),
                },
                util_gl::MVertexText {
                    pos: vec2(p0.x, p1.y),
                    uv: vec2(uv0.x, uv1.y),
                },
                util_gl::MVertexText {
                    pos: vec2(p0.x, p1.y),
                    uv: vec2(uv0.x, uv1.y),
                },
                util_gl::MVertexText {
                    pos: vec2(p1.x, p0.y),
                    uv: vec2(uv1.x, uv0.y),
                },
                util_gl::MVertexText { pos: p1, uv: uv1 },
            ];
            for v in &mut vertices {
                let p = matrix.transform_point(Point2::from_vec(v.pos)).to_vec();
                v.pos.x = p.x;
                v.pos.y = p.y;
            }

            if let Some(vs) = vs.iter_mut().find(|v| v.0 == ()) {
                vs.1.extend(vertices);
            } else {
                vs.push(((), vertices.into()));
            }
            x += tex_scale.scale(ttf.glyph_advance_width(glyph_id));
            prev_glyph_id = Some(glyph_id);
        }
    }
}

pub fn find_glyph(ctx: &egui::Context, c: char, font_id: &egui::FontId) -> epaint::text::Glyph {
    let text = c.to_string();
    let galley =
        ctx.fonts_mut(|fonts| fonts.layout_no_wrap(text, font_id.clone(), egui::Color32::WHITE));
    galley.rows[0].row.glyphs[0]
}

mod filters {
    use super::egui_filechooser::{Filter, FilterId, Pattern};
    use tr::tr;

    const ALL_FILES: FilterId = FilterId(0);
    const ALL_MODELS: FilterId = FilterId(1);
    const CRAFT: FilterId = FilterId(2);
    const WAVEFRONT: FilterId = FilterId(3);
    const PEPAKURA: FilterId = FilterId(4);
    const STL: FilterId = FilterId(5);
    pub const PDF: FilterId = FilterId(6);
    const SVG: FilterId = FilterId(7);
    const PNG: FilterId = FilterId(8);
    const GLTF: FilterId = FilterId(9);
    pub const SVG_MULTIPAGE: FilterId = FilterId(10);

    pub fn ext(filter: Option<FilterId>) -> Option<&'static str> {
        let ext = match filter? {
            CRAFT => "craft",
            WAVEFRONT => "obj",
            PEPAKURA => "pdo",
            STL => "stl",
            PDF => "pdf",
            SVG | SVG_MULTIPAGE => "svg",
            PNG => "png",
            GLTF => "glb",
            _ => return None,
        };
        Some(ext)
    }

    pub fn craft() -> Filter {
        Filter {
            id: CRAFT,
            text: tr!("Papercraft") + " (*.craft)",
            globs: vec![Pattern::new("*.craft").unwrap()],
        }
    }

    pub fn all_models() -> Filter {
        Filter {
            id: ALL_MODELS,
            text: tr!("All models") + " (*.obj *.pdo *.stl *.gltf *.glb)",
            globs: vec![
                Pattern::new("*.obj").unwrap(),
                Pattern::new("*.pdo").unwrap(),
                Pattern::new("*.stl").unwrap(),
                Pattern::new("*.gltf").unwrap(),
                Pattern::new("*.glb").unwrap(),
            ],
        }
    }

    pub fn wavefront() -> Filter {
        Filter {
            id: WAVEFRONT,
            text: tr!("Wavefront") + " (*.obj)",
            globs: vec![Pattern::new("*.obj").unwrap()],
        }
    }

    pub fn pepakura() -> Filter {
        Filter {
            id: PEPAKURA,
            text: tr!("Pepakura") + " (*.pdo)",
            globs: vec![Pattern::new("*.pdo").unwrap()],
        }
    }

    pub fn stl() -> Filter {
        Filter {
            id: STL,
            text: tr!("Stl") + " (*.stl)",
            globs: vec![Pattern::new("*.stl").unwrap()],
        }
    }

    pub fn gltf() -> Filter {
        Filter {
            id: GLTF,
            text: tr!("glTF") + " (*.glb *.gltf)",
            globs: vec![
                Pattern::new("*.glb").unwrap(),
                Pattern::new("*.gltf").unwrap(),
            ],
        }
    }

    pub fn pdf() -> Filter {
        Filter {
            id: PDF,
            text: tr!("PDF documents") + " (*.pdf)",
            globs: vec![Pattern::new("*.pdf").unwrap()],
        }
    }

    pub fn svg() -> Filter {
        Filter {
            id: SVG,
            text: tr!("SVG images") + " (*.svg)",
            globs: vec![Pattern::new("*.svg").unwrap()],
        }
    }

    pub fn svg_multipage() -> Filter {
        Filter {
            id: SVG_MULTIPAGE,
            text: tr!("Inkscape SVG multipage") + " (*.svg)",
            globs: vec![Pattern::new("*.svg").unwrap()],
        }
    }

    pub fn png() -> Filter {
        Filter {
            id: PNG,
            text: tr!("PNG images") + " (*.png)",
            globs: vec![Pattern::new("*.png").unwrap()],
        }
    }

    pub fn all_files() -> Filter {
        Filter {
            id: ALL_FILES,
            text: tr!("All files"),
            globs: vec![],
        }
    }
}

static MAX_ANTIALIAS: LazyLock<i32> = LazyLock::new(|| {
    std::env::var("PAPERCRAFT_ANTIALIAS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(i32::MAX)
});

fn renderbuffer_storage_antialias<T: glr::BinderFBOTarget>(
    gl: &GlContext,
    width: i32,
    height: i32,
    fbo: &glr::BinderFramebufferT<T>,
    rbos: &[(&glr::Renderbuffer, u32)],
) -> i32 {
    unsafe {
        let rb_binder = BinderRenderbuffer::bind(rbos[0].0);
        for samples in MULTISAMPLES {
            gl.get_error(); //clear error
            if *samples > *MAX_ANTIALIAS {
                continue;
            }

            for (rbo, internal_format) in rbos {
                rb_binder.rebind(rbo);
                gl.renderbuffer_storage_multisample(
                    rb_binder.target(),
                    *samples,
                    *internal_format,
                    width,
                    height,
                );
            }
            if gl.get_error() == 0
                && gl.check_framebuffer_status(fbo.target()) == glow::FRAMEBUFFER_COMPLETE
            {
                log::debug!("antialias samples {}", *samples);
                return *samples;
            }
        }

        for (rbo, internal_format) in rbos {
            rb_binder.rebind(rbo);
            gl.renderbuffer_storage(rb_binder.target(), *internal_format, width, height);
        }
        log::debug!("antialias samples 0");
        0
    }
}

fn check_version() -> Result<(Version, String)> {
    let cli = reqwest::blocking::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .build()?;

    let req = cli
        .get("https://github.com/rodrigorc/papercraft/releases/latest")
        .build()?;
    let res = cli.execute(req)?.error_for_status()?;
    if !res.status().is_redirection() {
        log::warn!("Version check: expected a redirect, got {}", res.status());
        anyhow::bail!(tr!("Unknown version"));
    }
    let location = res
        .headers()
        .get(&reqwest::header::LOCATION)
        .ok_or_else(|| {
            log::warn!("Version check: no location header");
            anyhow::anyhow!(tr!("Unknown version"))
        })?
        .to_str()?;
    log::info!("Latest release at {location}");
    let slash = location.rfind('/').ok_or_else(|| {
        log::warn!("Version check: no version in '{location}'");
        anyhow::anyhow!(tr!("Unknown version"))
    })?;
    let version = &location[slash + 1..];
    let version = version.strip_prefix("v").unwrap_or(version);
    Ok((Version::new(version), String::from(location)))
}

impl eframe::App for GlobalContext {
    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        while let Ok(f) = self.idle_rx.try_recv() {
            f(ctx, self);
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let mut menu_action = egui::Panel::top("menu")
            .show(ui, |ui| self.build_menu_and_shortcuts_egui(ui))
            .inner;

        self.build_toolbar_egui(ui);

        self.build_statusbar_egui(ui);

        // The main area
        egui::CentralPanel::no_frame().show(ui, |ui| {
            let width = ui.available_width();

            egui::Panel::left("scene")
                .resizable(true)
                .default_size(width / 2.0)
                .size_range(80.0..=width - 80.0)
                .frame(egui::Frame::canvas(ui.style()))
                .show(ui, |ui| {
                    ui.take_available_space();
                    self.build_scene_egui(ui);
                });

            egui::CentralPanel::no_frame()
                .frame(egui::Frame::canvas(ui.style()))
                .show(ui, |ui| {
                    ui.take_available_space();
                    self.build_paper_egui(ui);
                });
        });

        self.build_about_egui(ui);
        self.build_config_dialog_egui(ui);
        self.build_options_dialog_egui(ui);
        self.build_modal_error_message_egui(ui);
        self.build_modal_file_dialog_egui(ui);
        self.build_modal_file_action_egui(ui);
        self.build_confirm_message_egui(ui, &mut menu_action);

        if let Some(menu_action) = menu_action {
            self.run_menu_action_egui(menu_action);
        }

        match self.quit_requested {
            Some(WithConfirm::Confirmed) => {
                ui.send_viewport_cmd(egui::ViewportCommand::Close);
            }
            Some(WithConfirm::Requested) => {
                self.quit_requested = None;
                self.open_confirmation_dialog_egui(
                    &tr!("Quit?"),
                    &tr!("The model has not been saved, continue anyway?"),
                    MenuAction::Quit(WithConfirm::Confirmed),
                );
            }
            None => {}
        }

        // Don't close unless it is explicitly allowed
        if self.quit_requested != Some(WithConfirm::Confirmed)
            && ui.input(|i| i.viewport().close_requested())
        {
            self.quit_requested = Some(self.check_modified());
            ui.send_viewport_cmd(egui::ViewportCommand::CancelClose);
        }

        if let Some((options, push_undo)) = self.options_applied.take() {
            self.set_papercraft_options(*options, push_undo);
            self.add_rebuild(RebuildFlags::all());
        }

        if let Some(new_config) = self.config_applied.take() {
            self.config = new_config;
            set_locale(&self.config.locale);
            self.add_rebuild(RebuildFlags::all());

            if self.config.light_mode {
                ui.global_style_mut(|s| s.visuals = egui::Theme::Light.default_visuals());
            } else {
                ui.global_style_mut(|s| s.visuals = egui::Theme::Dark.default_visuals());
            }

            match self.config.save() {
                Ok(_) => log::info!("Saved config {:?}", self.config),
                Err(e) => log::error!("Error saving config {e}"),
            }
        }

        if !ui.will_discard() {
            // Do the actual FBO rendering
            self.pre_render_egui(ui);
        }
    }
}

// imgui::Key::Escape
const _SHORTCUT_CANCEL: egui::KeyboardShortcut =
    egui::KeyboardShortcut::new(egui::Modifiers::NONE, egui::Key::Escape);
// imgui::Key::Enter
const SHORTCUT_OK: egui::KeyboardShortcut =
    egui::KeyboardShortcut::new(egui::Modifiers::NONE, egui::Key::Enter);
// imgui::Key::F5
// imgui::Key::Num1
const SHORTCUT_FACE_MODE: egui::KeyboardShortcut =
    egui::KeyboardShortcut::new(egui::Modifiers::NONE, egui::Key::F5);
const SHORTCUT_FACE_MODE_ALT: egui::KeyboardShortcut =
    egui::KeyboardShortcut::new(egui::Modifiers::NONE, egui::Key::Num1);
// imgui::Key::F6
// imgui::Key::Num2
const SHORTCUT_EDGE_MODE: egui::KeyboardShortcut =
    egui::KeyboardShortcut::new(egui::Modifiers::NONE, egui::Key::F6);
const SHORTCUT_EDGE_MODE_ALT: egui::KeyboardShortcut =
    egui::KeyboardShortcut::new(egui::Modifiers::NONE, egui::Key::Num2);
// imgui::Key::F7
// imgui::Key::Num3
const SHORTCUT_FLAP_MODE: egui::KeyboardShortcut =
    egui::KeyboardShortcut::new(egui::Modifiers::NONE, egui::Key::F7);
const SHORTCUT_FLAP_MODE_ALT: egui::KeyboardShortcut =
    egui::KeyboardShortcut::new(egui::Modifiers::NONE, egui::Key::Num3);
// (imgui::KeyMod::Ctrl, imgui::Key::Z),
const SHORTCUT_UNDO: egui::KeyboardShortcut =
    egui::KeyboardShortcut::new(egui::Modifiers::COMMAND, egui::Key::Z);
// imgui::Key::PageUp
const SHORTCUT_ISLAND_LABEL_UP: egui::KeyboardShortcut =
    egui::KeyboardShortcut::new(egui::Modifiers::NONE, egui::Key::PageUp);
// imgui::Key::PageDown
const SHORTCUT_ISLAND_LABEL_DOWN: egui::KeyboardShortcut =
    egui::KeyboardShortcut::new(egui::Modifiers::NONE, egui::Key::PageDown);
// imgui::Key::Home
const SHORTCUT_ISLAND_LABEL_TOP: egui::KeyboardShortcut =
    egui::KeyboardShortcut::new(egui::Modifiers::NONE, egui::Key::Home);
// imgui::Key::End
const SHORTCUT_ISLAND_LABEL_BOTTOM: egui::KeyboardShortcut =
    egui::KeyboardShortcut::new(egui::Modifiers::NONE, egui::Key::End);
// imgui::Key::S
const SHORTCUT_TOGGLE_SNAP: egui::KeyboardShortcut =
    egui::KeyboardShortcut::new(egui::Modifiers::NONE, egui::Key::S);
// (imgui::KeyMod::Ctrl, imgui::Key::R),
const SHORTCUT_REPACK: egui::KeyboardShortcut =
    egui::KeyboardShortcut::new(egui::Modifiers::COMMAND, egui::Key::R);
// (imgui::KeyMod::Ctrl, imgui::Key::Q),
const SHORTCUT_QUIT: egui::KeyboardShortcut =
    egui::KeyboardShortcut::new(egui::Modifiers::COMMAND, egui::Key::Q);
// (imgui::KeyMod::Ctrl, imgui::Key::O),
const SHORTCUT_OPEN: egui::KeyboardShortcut =
    egui::KeyboardShortcut::new(egui::Modifiers::COMMAND, egui::Key::O);
// (imgui::KeyMod::Ctrl, imgui::Key::S),
const SHORTCUT_SAVE: egui::KeyboardShortcut =
    egui::KeyboardShortcut::new(egui::Modifiers::COMMAND, egui::Key::S);
// (imgui::KeyMod::Ctrl | imgui::KeyMod::Shift, imgui::Key::S),
const SHORTCUT_SAVE_AS: egui::KeyboardShortcut = egui::KeyboardShortcut::new(
    egui::Modifiers::COMMAND.plus(egui::Modifiers::SHIFT),
    egui::Key::S,
);
// (imgui::KeyMod::Ctrl, imgui::Key::I),
const SHORTCUT_UPDATE_MODEL: egui::KeyboardShortcut =
    egui::KeyboardShortcut::new(egui::Modifiers::COMMAND, egui::Key::I);
// (imgui::KeyMod::Ctrl, imgui::Key::P),
const SHORTCUT_PRINTABLE: egui::KeyboardShortcut =
    egui::KeyboardShortcut::new(egui::Modifiers::COMMAND, egui::Key::P);
// imgui::Key::X
const SHORTCUT_TOGGLE_X_RAY: egui::KeyboardShortcut =
    egui::KeyboardShortcut::new(egui::Modifiers::NONE, egui::Key::X);
// imgui::Key::H
const SHORTCUT_TOGGLE_OVERLAP: egui::KeyboardShortcut =
    egui::KeyboardShortcut::new(egui::Modifiers::NONE, egui::Key::H);
// imgui::Key::P
const SHORTCUT_TOGGLE_PAPER: egui::KeyboardShortcut =
    egui::KeyboardShortcut::new(egui::Modifiers::NONE, egui::Key::P);
// imgui::Key::T
const SHORTCUT_TOGGLE_TEXTURE: egui::KeyboardShortcut =
    egui::KeyboardShortcut::new(egui::Modifiers::NONE, egui::Key::T);
// imgui::Key::D
const SHORTCUT_TOGGLE_3D_LINES: egui::KeyboardShortcut =
    egui::KeyboardShortcut::new(egui::Modifiers::NONE, egui::Key::D);
// imgui::Key::B
const SHORTCUT_TOGGLE_FLAPS: egui::KeyboardShortcut =
    egui::KeyboardShortcut::new(egui::Modifiers::NONE, egui::Key::B);
// imgui::Key::E
const SHORTCUT_TOGGLE_TEXTS: egui::KeyboardShortcut =
    egui::KeyboardShortcut::new(egui::Modifiers::NONE, egui::Key::E);

impl GlobalContext {
    fn build_menu_and_shortcuts_egui(&mut self, ui: &mut egui::Ui) -> Option<MenuAction> {
        let mut menu_action = None;

        egui::MenuBar::new().ui(ui, |ui| {
            ui.menu_button(tr!("File"), |ui| {
                if egui::Button::new(tr!("Open..."))
                    .shortcut_text(ui.format_shortcut(&SHORTCUT_OPEN))
                    .ui(ui)
                    .clicked()
                {
                    menu_action = Some(MenuAction::Open(self.check_modified()));
                }
                ui.add_enabled_ui(!self.data.papercraft().model().is_empty(), |ui| {
                    if egui::Button::new(tr!("Save"))
                        .shortcut_text(ui.format_shortcut(&SHORTCUT_SAVE))
                        .ui(ui)
                        .clicked()
                    {
                        menu_action = Some(MenuAction::Save);
                    }
                    if egui::Button::new(tr!("Save as..."))
                        .shortcut_text(ui.format_shortcut(&SHORTCUT_SAVE_AS))
                        .ui(ui)
                        .clicked()
                    {
                        menu_action = Some(MenuAction::SaveAs);
                    }
                });
                if self.modifiable() {
                    if egui::Button::new(tr!("Import model...")).ui(ui).clicked() {
                        menu_action = Some(MenuAction::ImportModel(self.check_modified()));
                    }
                    if egui::Button::new(tr!("Update with new model..."))
                        .shortcut_text(ui.format_shortcut(&SHORTCUT_UPDATE_MODEL))
                        .ui(ui)
                        .clicked()
                    {
                        menu_action = Some(MenuAction::UpdateModel(self.check_modified()));
                    }
                }
                if egui::Button::new(tr!("Export model...")).ui(ui).clicked() {
                    menu_action = Some(MenuAction::ExportObj);
                }
                if egui::Button::new(tr!("Generate Printable..."))
                    .shortcut_text(ui.format_shortcut(&SHORTCUT_PRINTABLE))
                    .ui(ui)
                    .clicked()
                {
                    menu_action = Some(MenuAction::GeneratePrintable);
                }

                ui.separator();

                if button_with_check(ui, self.config_opened.is_some(), tr!("Settings..."), [])
                    .clicked()
                {
                    menu_action = Some(MenuAction::ToggleSettings);
                }

                ui.separator();

                if egui::Button::new(tr!("Quit"))
                    .shortcut_text(ui.format_shortcut(&SHORTCUT_QUIT))
                    .ui(ui)
                    .clicked()
                {
                    menu_action = Some(MenuAction::Quit(self.check_modified()));
                }
            });
            ui.menu_button(tr!("Edit"), |ui| {
                if self.modifiable() {
                    if ui
                        .add_enabled(
                            self.data.can_undo(),
                            egui::Button::new(tr!("Undo"))
                                .shortcut_text(ui.format_shortcut(&SHORTCUT_UNDO)),
                        )
                        .clicked()
                    {
                        menu_action = Some(MenuAction::Undo);
                    }
                    ui.separator();
                }
                if button_with_check(
                    ui,
                    self.options_opened.is_some(),
                    tr!("Document properties"),
                    [&SHORTCUT_OK],
                )
                .clicked()
                {
                    menu_action = Some(MenuAction::ToggleDocProperties {
                        ignore_changes: true,
                    });
                }
                if self.modifiable() {
                    ui.separator();

                    if button_with_check(
                        ui,
                        self.data.ui.mode == MouseMode::Face,
                        tr!("Face/Island"),
                        [&SHORTCUT_FACE_MODE_ALT, &SHORTCUT_FACE_MODE],
                    )
                    .clicked()
                    {
                        self.set_mouse_mode(MouseMode::Face);
                    }
                    if button_with_check(
                        ui,
                        self.data.ui.mode == MouseMode::Edge,
                        tr!("Split/Join edge"),
                        [&SHORTCUT_EDGE_MODE_ALT, &SHORTCUT_EDGE_MODE],
                    )
                    .clicked()
                    {
                        self.set_mouse_mode(MouseMode::Edge);
                    }
                    if button_with_check(
                        ui,
                        self.data.ui.mode == MouseMode::Flap,
                        tr!("Flaps"),
                        [&SHORTCUT_FLAP_MODE_ALT, &SHORTCUT_FLAP_MODE],
                    )
                    .clicked()
                    {
                        self.set_mouse_mode(MouseMode::Flap);
                    }

                    ui.separator();

                    if button_with_check(
                        ui,
                        self.data.ui.snap,
                        tr!("Snap"),
                        [&SHORTCUT_TOGGLE_SNAP],
                    )
                    .clicked()
                    {
                        self.data.ui.snap.toggle();
                    }

                    ui.separator();

                    ui.menu_button(tr!("Pieces"), |ui| {
                        let selection = self.data.has_selected_islands();
                        ui.add_enabled_ui(selection, |ui| {
                            if egui::Button::new(tr!("Rename to previous label"))
                                .shortcut_text(ui.format_shortcut(&SHORTCUT_ISLAND_LABEL_UP))
                                .ui(ui)
                                .clicked()
                            {
                                menu_action =
                                    Some(MenuAction::MoveLabels(MoveInOrderDirection::Backward));
                            }
                            if egui::Button::new(tr!("Rename to next label"))
                                .shortcut_text(ui.format_shortcut(&SHORTCUT_ISLAND_LABEL_DOWN))
                                .ui(ui)
                                .clicked()
                            {
                                menu_action =
                                    Some(MenuAction::MoveLabels(MoveInOrderDirection::Forward));
                            }
                            if egui::Button::new(tr!("Rename to first label"))
                                .shortcut_text(ui.format_shortcut(&SHORTCUT_ISLAND_LABEL_TOP))
                                .ui(ui)
                                .clicked()
                            {
                                menu_action =
                                    Some(MenuAction::MoveLabels(MoveInOrderDirection::Start));
                            }
                            if egui::Button::new(tr!("Rename to last label"))
                                .shortcut_text(ui.format_shortcut(&SHORTCUT_ISLAND_LABEL_BOTTOM))
                                .ui(ui)
                                .clicked()
                            {
                                menu_action =
                                    Some(MenuAction::MoveLabels(MoveInOrderDirection::End));
                            }
                        });

                        ui.separator();

                        if egui::Button::new(tr!("Repack pieces"))
                            .shortcut_text(ui.format_shortcut(&SHORTCUT_REPACK))
                            .ui(ui)
                            .clicked()
                        {
                            menu_action = Some(MenuAction::RepackIslands {
                                alphabetically: false,
                            });
                        }
                        if egui::Button::new(tr!("Repack pieces alphabetically"))
                            .ui(ui)
                            .clicked()
                        {
                            menu_action = Some(MenuAction::RepackIslands {
                                alphabetically: true,
                            });
                        }

                        ui.separator();

                        ui.add_enabled_ui(selection, |ui| {
                            if egui::Button::new(tr!("Relabel from selection"))
                                .ui(ui)
                                .clicked()
                            {
                                menu_action = Some(MenuAction::ReorderLabels);
                            }
                        });
                    });
                }
            });
            ui.menu_button(tr!("View"), |ui| {
                ui.add_enabled_ui(self.data.papercraft().options().texture, |ui| {
                    if button_with_check(
                        ui,
                        self.data.ui.show_textures,
                        tr!("Textures"),
                        [&SHORTCUT_TOGGLE_TEXTURE],
                    )
                    .clicked()
                    {
                        menu_action =
                            Some(MenuAction::ToggleViewSetting(ViewSetting::ShowTextures));
                    }
                });
                if button_with_check(
                    ui,
                    self.data.ui.show_3d_lines,
                    tr!("3D lines"),
                    [&SHORTCUT_TOGGLE_3D_LINES],
                )
                .clicked()
                {
                    menu_action = Some(MenuAction::ToggleViewSetting(ViewSetting::Show3dLines));
                }
                if button_with_check(
                    ui,
                    self.data.ui.show_flaps,
                    tr!("Flaps"),
                    [&SHORTCUT_TOGGLE_FLAPS],
                )
                .clicked()
                {
                    menu_action = Some(MenuAction::ToggleViewSetting(ViewSetting::ShowFlaps));
                }
                if button_with_check(
                    ui,
                    self.data.ui.xray_selection,
                    tr!("X-ray selection"),
                    [&SHORTCUT_TOGGLE_X_RAY],
                )
                .clicked()
                {
                    menu_action = Some(MenuAction::ToggleViewSetting(ViewSetting::XraySelection));
                }
                if button_with_check(
                    ui,
                    self.data.ui.show_texts,
                    tr!("Texts"),
                    [&SHORTCUT_TOGGLE_TEXTS],
                )
                .clicked()
                {
                    menu_action = Some(MenuAction::ToggleViewSetting(ViewSetting::ShowTexts));
                }
                if button_with_check(
                    ui,
                    self.data.ui.draw_paper,
                    tr!("Paper"),
                    [&SHORTCUT_TOGGLE_PAPER],
                )
                .clicked()
                {
                    menu_action = Some(MenuAction::ToggleViewSetting(ViewSetting::DrawPaper));
                }
                if button_with_check(
                    ui,
                    self.data.ui.highlight_overlaps,
                    tr!("Highlight overlaps"),
                    [&SHORTCUT_TOGGLE_OVERLAP],
                )
                .clicked()
                {
                    menu_action = Some(MenuAction::ToggleViewSetting(
                        ViewSetting::HighlightOverlaps,
                    ));
                }
                if egui::Button::new(tr!("Reset views")).ui(ui).clicked() {
                    menu_action = Some(MenuAction::ResetViews);
                }
            });
            ui.menu_button(tr!("Help"), |ui| {
                if button_with_check(ui, self.about_visible, tr!("About..."), []).clicked() {
                    self.about_visible.toggle();
                }
            });
        });

        // With modal popups or keyboard focus, disable the shortcuts
        if ui.memory(|m| m.is_above_modal_layer(ui.layer_id())) && !ui.egui_wants_keyboard_input() {
            ui.input_mut(|i| {
                if self.modifiable() {
                    // face mode
                    if i.consume_shortcut(&SHORTCUT_FACE_MODE)
                        || i.consume_shortcut(&SHORTCUT_FACE_MODE_ALT)
                    {
                        self.set_mouse_mode(MouseMode::Face);
                    }
                    // edge mode
                    if i.consume_shortcut(&SHORTCUT_EDGE_MODE)
                        || i.consume_shortcut(&SHORTCUT_EDGE_MODE_ALT)
                    {
                        self.set_mouse_mode(MouseMode::Edge);
                    }
                    // flap mode
                    if i.consume_shortcut(&SHORTCUT_FLAP_MODE)
                        || i.consume_shortcut(&SHORTCUT_FLAP_MODE_ALT)
                    {
                        self.set_mouse_mode(MouseMode::Flap);
                    }

                    // undo
                    if i.consume_shortcut(&SHORTCUT_UNDO) {
                        menu_action = Some(MenuAction::Undo);
                    }
                    // in/decrease island labels
                    if i.consume_shortcut(&SHORTCUT_ISLAND_LABEL_UP) {
                        menu_action = Some(MenuAction::MoveLabels(MoveInOrderDirection::Backward));
                    }
                    if i.consume_shortcut(&SHORTCUT_ISLAND_LABEL_DOWN) {
                        menu_action = Some(MenuAction::MoveLabels(MoveInOrderDirection::Forward));
                    }
                    // move islands to front/back of order
                    if i.consume_shortcut(&SHORTCUT_ISLAND_LABEL_TOP) {
                        menu_action = Some(MenuAction::MoveLabels(MoveInOrderDirection::Start));
                    }
                    if i.consume_shortcut(&SHORTCUT_ISLAND_LABEL_BOTTOM) {
                        menu_action = Some(MenuAction::MoveLabels(MoveInOrderDirection::End));
                    }
                    // toggle snap mode
                    if i.consume_shortcut(&SHORTCUT_TOGGLE_SNAP) {
                        self.data.ui.snap ^= true;
                    }
                    // repack pieces
                    if i.consume_shortcut(&SHORTCUT_REPACK) {
                        menu_action = Some(MenuAction::RepackIslands {
                            alphabetically: false,
                        });
                    }
                }
                // quit
                /* this is by default
                if i.consume_shortcut(&SHORTCUT_QUIT) {
                    menu_action = Some(MenuAction::Quit(self.check_modified()));
                } */

                // toggle 3D x-ray
                if i.consume_shortcut(&SHORTCUT_TOGGLE_X_RAY) {
                    menu_action = Some(MenuAction::ToggleViewSetting(ViewSetting::XraySelection));
                }
                // toggle paper overlap highlight
                if i.consume_shortcut(&SHORTCUT_TOGGLE_OVERLAP) {
                    menu_action = Some(MenuAction::ToggleViewSetting(
                        ViewSetting::HighlightOverlaps,
                    ));
                }
                // toggle drawing paper layout
                if i.consume_shortcut(&SHORTCUT_TOGGLE_PAPER) {
                    menu_action = Some(MenuAction::ToggleViewSetting(ViewSetting::DrawPaper));
                }
                // toggle showing texture
                if self.data.papercraft().options().texture
                    && i.consume_shortcut(&SHORTCUT_TOGGLE_TEXTURE)
                {
                    menu_action = Some(MenuAction::ToggleViewSetting(ViewSetting::ShowTextures));
                }
                // toggle 3D model edge lines
                if i.consume_shortcut(&SHORTCUT_TOGGLE_3D_LINES) {
                    menu_action = Some(MenuAction::ToggleViewSetting(ViewSetting::Show3dLines));
                }
                // toggle showing paper flaps
                if i.consume_shortcut(&SHORTCUT_TOGGLE_FLAPS) {
                    menu_action = Some(MenuAction::ToggleViewSetting(ViewSetting::ShowFlaps));
                }
                // toggle showing paper piece labels
                if i.consume_shortcut(&SHORTCUT_TOGGLE_TEXTS) {
                    menu_action = Some(MenuAction::ToggleViewSetting(ViewSetting::ShowTexts));
                }
                // open
                if i.consume_shortcut(&SHORTCUT_OPEN) {
                    menu_action = Some(MenuAction::Open(self.check_modified()));
                }
                // save as ...
                if i.consume_shortcut(&SHORTCUT_SAVE_AS) {
                    menu_action = Some(MenuAction::SaveAs);
                }
                // save
                if i.consume_shortcut(&SHORTCUT_SAVE) {
                    menu_action = Some(MenuAction::Save);
                }
                // update with new model
                if i.consume_shortcut(&SHORTCUT_UPDATE_MODEL) {
                    menu_action = Some(MenuAction::UpdateModel(self.check_modified()));
                }
                //generate paper printable
                if i.consume_shortcut(&SHORTCUT_PRINTABLE) {
                    menu_action = Some(MenuAction::GeneratePrintable);
                }
                // show/hide document properties
                if i.consume_shortcut(&SHORTCUT_OK) {
                    menu_action = Some(MenuAction::ToggleDocProperties {
                        ignore_changes: false,
                    });
                }
            });
        }

        menu_action
    }

    fn pre_render_egui(&mut self, ui: &mut egui::Ui) {
        if self.data.ui.show_texts {
            // SHOW_TEXTS is handled a bit differently.
            self.rebuild |= RebuildFlags::SHOW_TEXTS;
        }
        self.prepare_render(ui, self.rebuild);
        if self.rebuild.intersects(RebuildFlags::ANY_REDRAW_SCENE) {
            if self.rebuild.contains(RebuildFlags::SCENE_FBO) {
                let fbo = BinderFramebuffer::bind(&self.gl_fixs.fbo_scene);
                renderbuffer_storage_antialias(
                    &self.gl_fixs.gl,
                    self.sz_scene.x as i32,
                    self.sz_scene.y as i32,
                    &fbo,
                    &[
                        (&self.gl_fixs.rbo_scene_color, glow::RGBA8),
                        (&self.gl_fixs.rbo_scene_depth, glow::DEPTH_COMPONENT),
                    ],
                );
            }
            let vp = glr::PushViewport::new(&self.gl_fixs.gl);
            let _fb_binder = BinderFramebuffer::bind(&self.gl_fixs.fbo_scene);
            vp.viewport(0, 0, self.sz_scene.x as i32, self.sz_scene.y as i32);
            unsafe {
                let bg = self.data.papercraft().options().scene_bg_color.0;
                self.gl_fixs.gl.clear_color(bg.r, bg.g, bg.b, bg.a);
                self.gl_fixs.gl.clear_depth_f32(1.0);
                self.gl_fixs
                    .gl
                    .clear(glow::COLOR_BUFFER_BIT | glow::DEPTH_BUFFER_BIT);
            }
            let scale = 1.0; //imgui.io().display_scale();
            render_scene(
                &self.gl_fixs,
                &self.data.ui.trans_scene,
                Some(self.sz_scene / (2.0 * scale)),
                self.data.ui.show_textures,
                &self.gl_model,
                &self.gl_view,
            );
        }

        if self.rebuild.intersects(RebuildFlags::ANY_REDRAW_PAPER) {
            if self.rebuild.contains(RebuildFlags::PAPER_FBO) {
                let fbo = BinderFramebuffer::bind(&self.gl_fixs.fbo_paper);
                renderbuffer_storage_antialias(
                    &self.gl_fixs.gl,
                    self.sz_paper.x as i32,
                    self.sz_paper.y as i32,
                    &fbo,
                    &[
                        (&self.gl_fixs.rbo_paper_color, glow::RGBA8),
                        (&self.gl_fixs.rbo_paper_stencil, glow::STENCIL_INDEX),
                    ],
                );
            }
            let vp = glr::PushViewport::new(&self.gl_fixs.gl);
            let _fb_binder = BinderFramebuffer::bind(&self.gl_fixs.fbo_paper);
            vp.viewport(0, 0, self.sz_paper.x as i32, self.sz_paper.y as i32);
            render_paper(
                &self.gl_fixs,
                None,
                &self.data.ui,
                self.data.papercraft().options(),
                &self.gl_model,
                &self.gl_view,
            );
        }

        self.rebuild = RebuildFlags::empty();
    }

    fn build_scene_egui(&mut self, ui: &mut egui::Ui) {
        canvas3d_egui(ui, &mut self.scene_ui_status);

        let mouse_pos = self.scene_ui_status.mouse_pos;
        let (mods, zoom) = ui.input(|i| {
            let mut zoom = i.smooth_scroll_delta().y;
            if zoom == 0.0 {
                if i.key_pressed(egui::Key::Minus) {
                    zoom = -10.0;
                } else if i.key_pressed(egui::Key::Plus) {
                    zoom = 10.0;
                }
            }
            (modifiers_egui(i), zoom)
        });

        if self.scene_ui_status.action != Canvas3dAction::None {
            'zoom: {
                let dz = match zoom {
                    x if x < 0.0 => 1.0 / (1.0 - zoom / 100.0),
                    x if x > 0.0 => 1.0 + zoom / 100.0,
                    _ => break 'zoom,
                };
                let flags = self.data.scene_zoom(self.sz_scene, mouse_pos, dz);
                self.add_rebuild(flags);
            }
        }

        let flags = match &self.scene_ui_status.action {
            Canvas3dAction::Hovering => self.data.scene_hover_event(self.sz_scene, mouse_pos, mods),
            Canvas3dAction::Pressed(MouseButton::Left)
            | Canvas3dAction::Dragging(MouseButton::Left) => self
                .data
                .scene_button1_click_event(self.sz_scene, mouse_pos),
            Canvas3dAction::Pressed(MouseButton::Right)
            | Canvas3dAction::Dragging(MouseButton::Right) => self
                .data
                .scene_button2_click_event(self.sz_scene, mouse_pos),
            Canvas3dAction::DoubleClicked(MouseButton::Left) => {
                self.data.scene_button1_dblclick_event(
                    self.sz_scene,
                    mouse_pos,
                    mods,
                    self.gl_view.paper_vertices.data(),
                )
            }
            Canvas3dAction::Released(MouseButton::Left) => {
                self.data
                    .scene_button1_release_event(self.sz_scene, mouse_pos, mods)
            }
            _ => RebuildFlags::empty(),
        };
        self.add_rebuild(flags);

        let rect = ui.max_rect();

        let scale = ui.pixels_per_point();
        let sz_scene = scale * vec2(rect.width(), rect.height());

        // Resize FBOs
        if sz_scene != self.sz_scene && sz_scene.x > 1.0 && sz_scene.y > 1.0 {
            self.add_rebuild(RebuildFlags::SCENE_FBO);
            self.sz_scene = sz_scene;

            self.data.ui.trans_scene.persp =
                cgmath::perspective(Deg(60.0), sz_scene.x / sz_scene.y, 1.0, 100.0);
            self.data.ui.trans_scene.persp_inv = self.data.ui.trans_scene.persp.invert().unwrap();
        }

        let cb = egui::PaintCallback {
            rect,
            callback: {
                let gl_fixs = self.gl_fixs.clone();
                Arc::new(egui_glow::CallbackFn::new(move |info, _painter| {
                    unsafe {
                        if let Some(t) = _painter.texture(egui::TextureId::default()) {
                            *gl_fixs.font_tex.lock().unwrap() = Some(t);
                        }

                        let vp = info.viewport_in_pixels();
                        // blit the FBO to the real FB
                        let _read_fb_binder = BinderReadFramebuffer::bind(&gl_fixs.fbo_scene);
                        //dbg!((sz_scene, vp.width_px, vp.height_px));
                        gl_fixs.gl.blit_framebuffer(
                            0,
                            0,
                            vp.width_px,
                            vp.height_px,
                            vp.left_px,
                            vp.from_bottom_px,
                            vp.left_px + vp.width_px,
                            vp.from_bottom_px + vp.height_px,
                            glow::COLOR_BUFFER_BIT,
                            glow::NEAREST,
                        );
                    }
                }))
            },
        };
        ui.painter().add(cb);
    }

    fn build_paper_egui(&mut self, ui: &mut egui::Ui) {
        canvas3d_egui(ui, &mut self.paper_ui_status);

        let mouse_pos = self.paper_ui_status.mouse_pos;
        let (mods, zoom) = ui.input(|i| {
            let mut zoom = i.smooth_scroll_delta().y;
            if zoom == 0.0 {
                if i.key_pressed(egui::Key::Minus) {
                    zoom = -10.0;
                } else if i.key_pressed(egui::Key::Plus) {
                    zoom = 10.0;
                }
            }
            (modifiers_egui(i), zoom)
        });

        if self.paper_ui_status.action != Canvas3dAction::None {
            'zoom: {
                let dz = match zoom {
                    x if x < 0.0 => 1.0 / (1.0 - zoom / 100.0),
                    x if x > 0.0 => 1.0 + zoom / 100.0,
                    _ => break 'zoom,
                };
                let flags = self.data.paper_zoom(self.sz_paper, mouse_pos, dz);
                self.add_rebuild(flags);
            }
        }

        let flags = match &self.paper_ui_status.action {
            Canvas3dAction::Hovering => self.data.paper_hover_event(self.sz_paper, mouse_pos, mods),
            Canvas3dAction::Clicked(MouseButton::Left)
            | Canvas3dAction::DoubleClicked(MouseButton::Left) => self
                .data
                .paper_button1_click_event(self.sz_paper, mouse_pos, mods, self.modifiable()),
            Canvas3dAction::Released(MouseButton::Left) => {
                self.data
                    .paper_button1_release_event(self.sz_paper, mouse_pos, mods)
            }
            Canvas3dAction::Pressed(MouseButton::Right)
            | Canvas3dAction::Dragging(MouseButton::Right) => {
                self.data.paper_button2_event(self.sz_paper, mouse_pos)
            }
            Canvas3dAction::Pressed(MouseButton::Left) => {
                self.data.paper_button1_grab_event(
                    self.sz_paper,
                    mouse_pos,
                    None,
                    mods,
                    /*dragging*/ false,
                    self.gl_view.paper_vertices.data(),
                )
            }
            Canvas3dAction::Dragging(MouseButton::Left) => {
                self.data.paper_button1_grab_event(
                    self.sz_paper,
                    mouse_pos,
                    Some(self.paper_ui_status.mouse_pos_on_drag),
                    mods,
                    /*dragging*/ true,
                    self.gl_view.paper_vertices.data(),
                )
            }
            Canvas3dAction::DragEnd(MouseButton::Left) => {
                self.data.paper_button1_drag_complete_event()
            }
            _ => RebuildFlags::empty(),
        };
        self.add_rebuild(flags);

        let rect = ui.max_rect();
        let scale = ui.pixels_per_point();
        let sz_paper = scale * vec2(rect.width(), rect.height());

        // Resize FBOs
        if sz_paper != self.sz_paper && sz_paper.x > 1.0 && sz_paper.y > 1.0 {
            self.add_rebuild(RebuildFlags::PAPER_FBO);
            self.sz_paper = sz_paper;

            self.data.ui.trans_paper.ortho = util_3d::ortho2d(sz_paper.x, sz_paper.y);
        }

        let cb = egui::PaintCallback {
            rect: ui.max_rect(),
            callback: {
                let gl_fixs = self.gl_fixs.clone();
                Arc::new(egui_glow::CallbackFn::new(move |info, _painter| {
                    unsafe {
                        let vp = info.viewport_in_pixels();
                        // blit the FBO to the real FB
                        let _read_fb_binder = BinderReadFramebuffer::bind(&gl_fixs.fbo_paper);
                        //dbg!((sz_paper, vp.width_px, vp.height_px));
                        gl_fixs.gl.blit_framebuffer(
                            0,
                            0,
                            vp.width_px,
                            vp.height_px,
                            vp.left_px,
                            vp.from_bottom_px,
                            vp.left_px + vp.width_px,
                            vp.from_bottom_px + vp.height_px,
                            glow::COLOR_BUFFER_BIT,
                            glow::NEAREST,
                        );
                    }
                }))
            },
        };

        let painter = ui.painter();
        painter.add(cb);

        let pos = scale * vec2(rect.min.x, rect.min.y);
        if let Some(sel_rect) = self.data.pre_selection_rectangle() {
            if !sel_rect.is_null() {
                let sel_a = (pos
                    + self
                        .data
                        .ui
                        .trans_paper
                        .paper_unclick(self.sz_paper, sel_rect.a))
                    / scale;
                let sel_b = (pos
                    + self
                        .data
                        .ui
                        .trans_paper
                        .paper_unclick(self.sz_paper, sel_rect.b))
                    / scale;
                painter.add(epaint::RectShape::new(
                    egui::Rect {
                        min: to_epos2(sel_a),
                        max: to_epos2(sel_b),
                    },
                    4.0,
                    egui::Color32::from_rgba_unmultiplied(64, 64, 64, 128),
                    egui::Stroke::new(2.0, egui::Color32::from_rgba_unmultiplied(52, 52, 255, 255)),
                    egui::StrokeKind::Middle,
                ));
            }
        }
        if let Some((p0, p1, sel0)) = self.data.snapping_edge() {
            let p0 = (pos + self.data.ui.trans_paper.paper_unclick(self.sz_paper, p0)) / scale;
            let p1 = (pos + self.data.ui.trans_paper.paper_unclick(self.sz_paper, p1)) / scale;

            let c = egui::Color32::from_rgba_unmultiplied(51, 51, 255, 128);
            let v = (p1 - p0).normalize_to(5.0);
            let p = vec2(-v.y, v.x);
            let mut v0 = -v;
            let mut v1 = v;
            if sel0 {
                v0 *= -1.0;
            } else {
                v1 *= -1.0;
            }

            painter.add(epaint::PathShape::convex_polygon(
                vec![
                    to_epos2(p0 - p + v0),
                    to_epos2(p1 - p + v1),
                    to_epos2(p1 + p + v1),
                    to_epos2(p0 + p + v0),
                ],
                c,
                epaint::PathStroke::NONE,
            ));
            painter.add(epaint::CircleShape::filled(
                to_epos2(if sel0 { p0 } else { p1 }),
                10.0,
                c,
            ));
        }
    }

    fn build_toolbar_egui(&mut self, ui: &mut egui::Ui) {
        // The toolbar
        if !self.modifiable() {
            return;
        }

        // Each image is 48x48
        const W: f32 = 48.0 / 128.0;
        const H: f32 = 48.0 / 128.0;
        let size = egui::Vec2::new(48.0, 48.0);
        egui::Panel::top("toolbar").show(ui, |ui| {
            let image_0 = egui::Image::new(&self.icons_tex)
                .uv(egui::Rect {
                    min: egui::Pos2::new(0.0, 0.0),
                    max: egui::Pos2::new(W, H),
                })
                .atom_size(size);
            let image_1 = egui::Image::new(&self.icons_tex)
                .uv(egui::Rect {
                    min: egui::Pos2::new(W, 0.0),
                    max: egui::Pos2::new(2.0 * W, H),
                })
                .atom_size(size);
            let image_2 = egui::Image::new(&self.icons_tex)
                .uv(egui::Rect {
                    min: egui::Pos2::new(0.0, H),
                    max: egui::Pos2::new(W, 2.0 * H),
                })
                .atom_size(size);
            ui.horizontal(|ui| {
                ui.spacing_mut().button_padding = egui::Vec2::new(2.0, 2.0);

                if egui::Button::new(image_0)
                    .selected(self.data.ui.mode == MouseMode::Face)
                    .ui(ui)
                    .clicked()
                {
                    self.set_mouse_mode(MouseMode::Face);
                }
                if egui::Button::new(image_1)
                    .selected(self.data.ui.mode == MouseMode::Edge)
                    .ui(ui)
                    .clicked()
                {
                    self.set_mouse_mode(MouseMode::Edge);
                }
                if egui::Button::new(image_2)
                    .selected(self.data.ui.mode == MouseMode::Flap)
                    .ui(ui)
                    .clicked()
                {
                    self.set_mouse_mode(MouseMode::Flap);
                }
            });
        });
    }

    fn build_statusbar_egui(&mut self, ui: &mut egui::Ui) {
        // The status bar
        let status_text = match self.data.ui.mode {
            MouseMode::Face => tr!(
                "Face mode. Click to select a piece. Drag on paper to move it. Shift-drag on paper to rotate it."
            ),
            MouseMode::Edge => tr!(
                "Edge mode. Click on an edge to split/join pieces. Shift-click to join a full strip of quads. Alt-click to auto-join pieces."
            ),
            MouseMode::Flap => tr!(
                "Flap mode. Click on an edge to swap the side of a flap. Shift-click to hide a flap."
            ),
            MouseMode::ReadOnly => tr!(
                "View mode. Click to highlight a piece. Move the mouse over an edge to highlight the matching pair."
            ),
        };
        egui::Panel::bottom("status")
            .show(ui, |ui| egui::Label::new(status_text).truncate().ui(ui));
    }

    fn build_about_egui(&mut self, ui: &egui::Ui) {
        egui::Window::new(tr!("About..."))
            .id(ui.scope_id().with("about"))
            .resizable(false)
            .open(&mut self.about_visible)
            .show(ui, |ui| {
                ui.with_layout(egui::Layout::top_down(egui::Align::TOP).with_cross_align(egui::Align::Center), |ui| {

                    ui.image(&self.logo_tex);

                    ui.scope(|ui| {
                        ui.style_mut().override_font_id = Some(egui::FontId::proportional(20.0));
                        ui.label(tr!("Papercraft"));
                    });

                    ui.label("");

                    ui.label(tr!("Version {}", &self.current_version));

                    // Version check
                    match &self.check_version_status {
                        CheckVersionStatus::Checking => {
                            ui.add_enabled(false, egui::Button::new(tr!("Checking...")));
                        }
                        _ => {
                            if ui.button(tr!("Check for new version")).clicked() {
                                self.check_version_status = CheckVersionStatus::Checking;
                                std::thread::spawn({
                                    let ctx = egui::Context::clone(&ui);
                                    let idle_tx = self.idle_tx.clone();
                                    move || {
                                        let version = check_version();
                                        let _ = idle_tx.send(Box::new(|_, this| this.new_version_result(version)));
                                        ctx.request_repaint();
                                    }
                                });
                            }
                        }
                    }
                    match &self.check_version_status {
                        CheckVersionStatus::Error(err) => {
                            ui.scope(|ui| {
                                ui.style_mut().visuals.widgets.noninteractive.fg_stroke.color = egui::Color32::RED;
                                ui.label(err);
                            });
                        }
                        CheckVersionStatus::Current => {
                            ui.scope(|ui| {
                                ui.style_mut().visuals.widgets.noninteractive.fg_stroke.color = egui::Color32::GREEN;
                                ui.label(tr!("Already using latest version"));
                            });
                        }
                        CheckVersionStatus::Newer(version, url) => {
                            ui.hyperlink_to(tr!("New version {} available!", version), url);
                        }
                        _ => {
                            ui.label("");
                        }
                    }
                    ui.label(tr!("Papercraft is a tool to unwrap 3D models")); //url

                    ui.label("");

                    ui.hyperlink(env!("CARGO_PKG_REPOSITORY"));

                    ui.label("");

                    // Keep the legal text untranslated
                    ui.scope(|ui| {
                        ui.style_mut().override_font_id = Some(egui::FontId::proportional(8.0));
                        ui.label("© Copyright 2024-2027 - Rodrigo Rivas Costa");
                        ui.label("This program comes with absolutely no warranty.");
                        ui.hyperlink_to("See the GNU General Public License, version 3 or later for details.", "https://www.gnu.org/licenses/gpl-3.0.html");
                    });
                });
            });
    }

    fn build_config_dialog_egui(&mut self, ui: &mut egui::Ui) {
        let Some(config) = &mut self.config_opened else {
            return;
        };
        let mut opened = true;
        let mut applied = false;

        egui::Window::new(tr!("Settings"))
            .id(ui.scope_id().with("settings"))
            .resizable(false)
            .open(&mut opened)
            .show(ui, |ui| {
                egui::Grid::new("grid").num_columns(2).show(ui, |ui| {
                    ui.label(tr!("Language"));

                    let mut lang_idx = LANGUAGES
                        .iter()
                        .position(|(s, _)| *s == config.locale)
                        .unwrap_or(0);
                    if egui::ComboBox::from_id_salt(egui::IdSalt::new("lang"))
                        .show_index(ui, &mut lang_idx, LANGUAGES.len(), |i| LANGUAGES[i].1)
                        .changed()
                    {
                        config.locale = String::from(LANGUAGES[lang_idx].0);
                        applied = true;
                    }

                    ui.end_row();

                    ui.label(tr!("Theme"));

                    let mut theme_idx = if config.light_mode { 1 } else { 0 };
                    if egui::ComboBox::from_id_salt(egui::IdSalt::new("theme"))
                        .show_index(ui, &mut theme_idx, 2, |i| {
                            if i == 1 {
                                tr!("Theme" => "Light")
                            } else {
                                tr!("Theme" => "Dark")
                            }
                        })
                        .changed()
                    {
                        if theme_idx == 1 {
                            config.light_mode = true;
                        } else {
                            config.light_mode = false;
                        }
                        applied = true;
                    }

                    ui.end_row();
                });
            });

        if applied {
            self.config_applied = Some(config.clone());
        }
        if !opened {
            self.config_opened = None;
        }
    }

    fn build_options_dialog_egui(&mut self, ui: &mut egui::Ui) {
        let Some(mut options) = self.options_opened.take() else {
            return;
        };

        let modifiable = self.modifiable();
        let mut options_opened = true;
        let mut res = OptionsResult::None;
        egui::Window::new(tr!("Document properties"))
            .id(ui.scope_id().with("options"))
            .default_size(if modifiable {
                [650.0, 400.0]
            } else {
                [300.0, 100.0]
            })
            .open(&mut options_opened)
            .show(ui, |ui| {
                if modifiable {
                    res = self.build_full_options_inner_dialog_egui(ui, &mut options);
                } else {
                    self.build_read_only_options_inner_dialog_egui(ui, &options);
                }
            });

        // If the window was closed with the X
        if !options_opened {
            res = OptionsResult::Cancel;
        }

        let mut apply_options = None;
        self.options_opened = Some(options);

        match res {
            OptionsResult::None => (),
            OptionsResult::Ok => apply_options = self.options_opened.take(),
            OptionsResult::Cancel => self.options_opened = None,
            OptionsResult::Apply => apply_options.clone_from(&self.options_opened),
        }

        if let Some(apply_options) = apply_options {
            self.options_applied = Some((Box::new(apply_options), true));
        }
    }

    fn build_read_only_options_inner_dialog_egui(
        &mut self,
        ui: &mut egui::Ui,
        options: &PaperOptions,
    ) {
        let n_pieces = self.data.papercraft().num_islands();
        let n_flaps = self
            .data
            .papercraft()
            .model()
            .edges()
            .filter(|(e, _)| {
                matches!(
                    self.data.papercraft().edge_status(*e),
                    paper::EdgeStatus::Cut(_)
                )
            })
            .count();
        let bbox = self.data.papercraft().model().bounding_box();
        let model_size = (bbox.1 - bbox.0) * options.scale;
        let Vector3 { x, y, z } = model_size;
        let size = format!("{x:.0} × {y:.0} × {z:.0}");
        ui.label(&tr!(
            "Number of pieces: {0}\nNumber of flaps: {1}\nReal size (mm): {2}",
            n_pieces,
            n_flaps,
            size
        ));
    }

    fn build_full_options_inner_dialog_egui(
        &mut self,
        ui: &mut egui::Ui,
        options: &mut PaperOptions,
    ) -> OptionsResult {
        let mut res = OptionsResult::None;

        egui::Panel::bottom("buttons").show(ui, |ui| {
            ui.horizontal(|ui| {
                if ui.button(tr!("OK")).clicked() {
                    res = OptionsResult::Ok;
                }
                if ui.button(tr!("Cancel")).clicked() {
                    res = OptionsResult::Cancel;
                }
                if ui.button(tr!("Apply")).clicked() {
                    res = OptionsResult::Apply;
                }
            });
        });

        egui::CentralPanel::no_frame().show(ui, |ui| {
            egui::ScrollArea::vertical()
                .scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::VisibleWhenNeeded)
                .show(ui, |ui| {
                    collapsing_header(ui, "model", true, tr!("Model"), false, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(tr!("Scale"));
                            ui.add(egui::DragValue::new(&mut options.scale).speed(0.1).range(0.00001..=10000.0));

                            let bbox = self.data.papercraft().model().bounding_box();
                            let unscaled_size = bbox.1 - bbox.0;
                            let Vector3 {
                                x: mut size_x,
                                y: mut size_y,
                                z: mut size_z,
                            } = unscaled_size * options.scale;

                            let fmt_int = || egui::ValueFormat::default().max_decimals(0);

                            ui.label(tr!("Real size (mm)"));

                            ui.add_enabled_ui(unscaled_size.x > 0.0, |ui| {
                                if ui.add(egui::DragValue::new(&mut size_x).format(fmt_int()).speed(1.0).range(1.0..=50000.0)).changed() {
                                    if size_x > 0.0 {
                                        options.scale = size_x / unscaled_size.x;
                                    }
                                }
                            });
                            ui.label("×");
                            ui.add_enabled_ui(unscaled_size.y > 0.0, |ui| {
                                if ui.add(egui::DragValue::new(&mut size_y).format(fmt_int()).speed(1.0).range(1.0..=50000.0)).changed() {
                                    if size_y > 0.0 {
                                        options.scale = size_y / unscaled_size.y;
                                    }
                                }
                            });
                            ui.label("×");
                            ui.add_enabled_ui(unscaled_size.z > 0.0, |ui| {
                                if ui.add(egui::DragValue::new(&mut size_z).format(fmt_int()).speed(1.0).range(1.0..=50000.0)).changed() {
                                    if size_z > 0.0 {
                                        options.scale = size_z / unscaled_size.z;
                                    }
                                }
                            });

                            // Fix the scale to a sane value
                            options.scale = options.scale.max(0.0);

                        });

                        ui.horizontal(|ui| {
                            ui.add_enabled_ui(self.data.papercraft().model().has_textures(), |ui| {
                                ui.checkbox(&mut options.texture, tr!("Textured"));
                                ui.checkbox(&mut options.tex_filter, tr!("Texture filter"));
                            });
                        });

                        collapsing_header(ui, "flaps", false, tr!("Flaps"), false, |ui| {
                            ui.horizontal(|ui| {
                                static FLAP_STYLES: &[FlapStyle] = &[
                                    FlapStyle::Textured,
                                    FlapStyle::HalfTextured,
                                    FlapStyle::White,
                                    FlapStyle::None,
                                ];
                                fn fmt_flap_style(s: FlapStyle) -> String {
                                    match s {
                                        FlapStyle::Textured => tr!("FlapStyle" => "Textured"),
                                        FlapStyle::HalfTextured => tr!("FlapStyle" => "Half textured"),
                                        FlapStyle::White => tr!("FlapStyle" => "White"),
                                        FlapStyle::None => tr!("FlapStyle" => "None"),
                                    }
                                }
                                ui.label(tr!("Style"));
                                egui::ComboBox::from_id_salt(egui::IdSalt::new("style"))
                                    .selected_text(fmt_flap_style(options.flap_style))
                                    .show_ui(ui, |ui| {
                                        for o in FLAP_STYLES {
                                            if ui.selectable_label(options.flap_style == *o, fmt_flap_style(*o)).clicked() {
                                                options.flap_style = *o;
                                            }
                                        }
                                    });

                                ui.label(tr!("Shadow"));
                                ui.add(egui::DragValue::new(&mut options.shadow_flap_alpha).speed(0.01).range(0.0..=1.0));

                                ui.checkbox(&mut options.flap_double, tr!("Double flap"));

                            });

                            ui.horizontal(|ui| {
                                ui.label(tr!("Width"));
                                ui.add(egui::DragValue::new(&mut options.flap_width).speed(0.1).range(0.0..=1000.0));
                                ui.label(tr!("mm"));

                                ui.label(tr!("Angle"));
                                ui.add(egui::DragValue::new(&mut options.flap_angle).speed(0.1).range(0.0..=180.0));
                                ui.label(tr!("deg"));

                            });
                        });
                        collapsing_header(ui, "folds", false, tr!("Folds"), false, |ui| {
                            ui.horizontal(|ui| {
                                static FOLD_STYLES: &[FoldStyle] = &[
                                    FoldStyle::Full,
                                    FoldStyle::FullAndOut,
                                    FoldStyle::Out,
                                    FoldStyle::In,
                                    FoldStyle::InAndOut,
                                    FoldStyle::None,
                                ];
                                fn fmt_fold_style(s: FoldStyle) -> String {
                                    match s {
                                        FoldStyle::Full => tr!("FoldStyle" => "Full line"),
                                        FoldStyle::FullAndOut => {
                                            tr!("FoldStyle" => "Full & out segment")
                                        }
                                        FoldStyle::Out => tr!("FoldStyle" => "Out segment"),
                                        FoldStyle::In => tr!("FoldStyle" => "In segment"),
                                        FoldStyle::InAndOut => tr!("FoldStyle" => "Out & in segment"),
                                        FoldStyle::None => tr!("FoldStyle" => "None"),
                                    }
                                }
                                ui.label(tr!("Style"));
                                egui::ComboBox::from_id_salt(egui::IdSalt::new("style"))
                                    .selected_text(fmt_fold_style(options.fold_style))
                                    .show_ui(ui, |ui| {
                                        for o in FOLD_STYLES {
                                            if ui.selectable_label(options.fold_style == *o, fmt_fold_style(*o)).clicked() {
                                                options.fold_style = *o;
                                            }
                                        }
                                    });

                                ui.add_enabled_ui(
                                    !matches!(options.fold_style, FoldStyle::None | FoldStyle::Full),
                                    |ui| {
                                        ui.label(tr!("Length"));
                                        ui.add(egui::DragValue::new(&mut options.fold_line_len).speed(0.1).range(0.0..=25.0));
                                        ui.label(tr!("mm"));
                                    });
                            });

                            ui.add_enabled_ui(
                                !matches!(options.fold_style, FoldStyle::None),
                                |ui| {
                                    // These don't use LineConfig in Options for historic reasons.
                                    let mut fold_line = LineConfig {
                                        thick: options.fold_line_width,
                                        color: options.fold_line_color.0,
                                    };
                                    build_line_config_egui(
                                        ui,
                                        &mut fold_line,
                                        tr!("Line"),
                                        tr!("mm"),
                                    );
                                    options.fold_line_width = fold_line.thick.max(0.0);
                                    options.fold_line_color.0 = fold_line.color;

                                    ui.horizontal(|ui| {
                                        // This is for both editors
                                        ui.spacing_mut().text_edit_width = 150.0;

                                        ui.label(tr!("Patterns:"));
                                        ui.label("(?)")
                                            .on_hover_text(tr!("Patterns are written as a list of numbers, each a length in millimeters (with 0.1 mm precision) representing the lengths of \"dash-space-dash-space\"."));
                                        ui.label(tr!("Mountains"));
                                        edit_with_memo(ui, "mountain",
                                            &mut options.fold_pattern_mountain,
                                            |x| x.to_string(),
                                            |x, text| {
                                                if let Ok(dash) = text.parse() {
                                                    *x = dash;
                                                }
                                            },
                                        );
                                        ui.label(tr!("Valleys"));
                                        edit_with_memo(ui, "valley",
                                            &mut options.fold_pattern_valley,
                                            |x| x.to_string(),
                                            |x, text| {
                                                if let Ok(dash) = text.parse() {
                                                    *x = dash;
                                                }
                                            },
                                        );
                                    });

                                    ui.horizontal(|ui| {
                                        ui.label(tr!("Hidden fold angle"));
                                        ui.add(egui::DragValue::new(&mut options.hidden_line_angle).speed(0.1).range(0.0..=180.0));
                                        ui.label(tr!("deg"));
                                    });
                                });
                        });
                        collapsing_header(ui, "cuts", false, tr!("Cuts"), false, |ui| {
                            {
                                let mut cut_line = LineConfig {
                                    thick: options.cut_line_width,
                                    color: options.cut_line_color.0,
                                };
                                build_line_config_egui(
                                    ui,
                                    &mut cut_line,
                                    tr!("Rims"),
                                    tr!("mm"),
                                );
                                options.cut_line_width = cut_line.thick.max(0.0);
                                options.cut_line_color.0 = cut_line.color;
                            }
                            {
                                let mut tab_line = LineConfig {
                                    thick: options.tab_line_width,
                                    color: options.tab_line_color.0,
                                };
                                build_line_config_egui(
                                    ui,
                                    &mut tab_line,
                                    tr!("Tabs"),
                                    tr!("mm"),
                                );
                                options.tab_line_width = tab_line.thick.max(0.0);
                                options.tab_line_color.0 = tab_line.color;
                            }
                        });
                        collapsing_header(ui, "info", false, tr!("Information"), false, |ui| {
                            self.build_read_only_options_inner_dialog_egui(ui, &options);
                        });
                    });
                    collapsing_header(ui, "layout", true, tr!("Layout"), false, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(tr!("Pages"));
                            ui.add(egui::DragValue::new(&mut options.pages).range(1..=10000));
                            ui.scope(|ui| {
                                ui.style_mut().spacing.item_spacing.x = 0.0;
                                ui.style_mut().spacing.button_padding = egui::vec2(4.0, -5.0);
                                if ui.button("-").clicked() {
                                    if options.pages > 0 {
                                        options.pages -= 1;
                                    }
                                }
                                if ui.button("+").clicked() {
                                    if options.pages < 10000 {
                                        options.pages += 1;
                                    }
                                }

                            });

                            ui.label(tr!("Columns"));
                            ui.add(egui::DragValue::new(&mut options.page_cols).range(1..=10000));
                            ui.scope(|ui| {
                                ui.style_mut().spacing.item_spacing.x = 0.0;
                                ui.style_mut().spacing.button_padding = egui::vec2(4.0, -5.0);
                                if ui.button("-").clicked() {
                                    if options.page_cols > 0 {
                                        options.page_cols -= 1;
                                    }
                                }
                                if ui.button("+").clicked() {
                                    if options.page_cols < 10000 {
                                        options.page_cols += 1;
                                    }
                                }

                            });
                        });

                        ui.horizontal(|ui| {
                            ui.checkbox(
                                &mut options.show_self_promotion,
                                tr!("Print Papercraft signature"),
                            );
                            ui.checkbox(
                                &mut options.show_page_number,
                                tr!("Print page number"),
                            );
                        });

                        ui.horizontal(|ui| {
                            static EDGE_ID_POSITIONS: &[EdgeIdPosition] = &[
                                EdgeIdPosition::None,
                                EdgeIdPosition::Outside,
                                EdgeIdPosition::Inside,
                            ];
                            fn fmt_edge_id_position(s: EdgeIdPosition) -> String {
                                match s {
                                    EdgeIdPosition::None => tr!("EdgeIdPos" => "None"),
                                    EdgeIdPosition::Outside => tr!("EdgeIdPos" => "Outside"),
                                    EdgeIdPosition::Inside => tr!("EdgeIdPos" => "Inside"),
                                }
                            }
                            ui.label(tr!("Edge id position"));
                            egui::ComboBox::from_id_salt(egui::IdSalt::new("edge_id_pos"))
                                .selected_text(fmt_edge_id_position(options.edge_id_position))
                                .show_ui(ui, |ui| {
                                    for o in EDGE_ID_POSITIONS {
                                        if ui.selectable_label(options.edge_id_position == *o, fmt_edge_id_position(*o)).clicked() {
                                            options.edge_id_position = *o;
                                        }
                                    }
                                });
                            ui.add_enabled_ui(options.edge_id_position != EdgeIdPosition::None, |ui| {
                                ui.label(tr!("Edge id font size"));
                                ui.add(egui::DragValue::new(&mut options.edge_id_font_size).speed(1.0).range(1.0..=72.0));
                                ui.label(tr!("pt"));
                            });
                        });

                        ui.checkbox(
                            &mut options.island_name_only,
                            tr!("Piece names only"),
                        );

                    });
                    collapsing_header(ui, "papersize", true, tr!("Paper size"), false, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(tr!("Width"));
                            ui.add(egui::DragValue::new(&mut options.page_size.0).range(1.0..=10000.0));
                            ui.label(tr!("mm"));

                            ui.label(tr!("Height"));
                            ui.add(egui::DragValue::new(&mut options.page_size.1).range(1.0..=10000.0));
                            ui.label(tr!("mm"));

                            ui.label(tr!("Resolution"));
                            ui.add(egui::DragValue::new(&mut options.resolution).range(1..=5000));
                            ui.label(tr!("dpi"));
                        });

                        struct PaperSize {
                            name: &'static str,
                            size: Vector2,
                        }

                        static PAPER_SIZES: &[PaperSize] = &[
                            PaperSize {
                                name: "A4",
                                size: vec2(210.0, 297.0),
                            },
                            PaperSize {
                                name: "A3",
                                size: vec2(297.0, 420.0),
                            },
                            PaperSize {
                                name: "Letter",
                                size: vec2(215.9, 279.4),
                            },
                            PaperSize {
                                name: "Legal",
                                size: vec2(215.9, 355.6),
                            },
                        ];

                        let portrait = options.page_size.1 >= options.page_size.0;
                        let paper_size = vec2(options.page_size.0, options.page_size.1);
                        let paper_size = PAPER_SIZES.iter().find(|s| {
                            s.size == paper_size || s.size == vec2(paper_size.y, paper_size.x)
                        });

                        egui::ComboBox::from_id_salt(egui::IdSalt::new("style"))
                            .selected_text(paper_size.map(|p| p.name).unwrap_or(""))
                            .show_ui(ui, |ui| {
                                for op in PAPER_SIZES {
                                    if ui.selectable_label(paper_size.is_some_and(|p| std::ptr::eq(p, op)), op.name).clicked() {
                                        options.page_size = (op.size.x, op.size.y);
                                        if !portrait {
                                            std::mem::swap(
                                                &mut options.page_size.0,
                                                &mut options.page_size.1,
                                            );
                                        }
                                    }
                                }
                            });

                        ui.horizontal(|ui| {
                            let mut new_portrait = portrait;
                            if ui.radio(portrait, tr!("Portrait")).clicked() {
                                new_portrait = true;
                            }
                            if ui.radio(!portrait, tr!("Landscape")).clicked() {
                                new_portrait = false;
                            }
                            if portrait != new_portrait {
                                std::mem::swap(&mut options.page_size.0, &mut options.page_size.1);
                            }
                        });
                    });
                    collapsing_header(ui, "ui", true, tr!("User interface"), false, |ui| {
                        ui.horizontal(|ui| {
                            ui.vertical(|ui| {
                                ui.set_max_width(290.0);
                                collapsing_header(ui, "3d", false, tr!("3D view"), true, |ui| {
                                    build_color_egui(ui, &mut options.scene_bg_color.0, tr!("Background"), egui::color_picker::Alpha::Opaque);
                                    build_line_config_egui(ui, &mut options.line3d_normal, tr!("Folds"), tr!("px"));
                                    build_line_config_egui(ui, &mut options.line3d_rim, tr!("Rims"), tr!("px"));
                                    build_line_config_egui(ui, &mut options.line3d_rim_tab, tr!("Rims with tab"), tr!("px"));
                                    build_line_config_egui(ui, &mut options.line3d_cut, tr!("Cuts"), tr!("px"));
                                });
                            });
                            ui.vertical(|ui| {
                                ui.set_max_width(290.0);
                                collapsing_header(ui, "paper", false, tr!("Paper view"), true, |ui| {
                                    build_color_egui(ui, &mut options.paper_bg_color.0, tr!("Background"), egui::color_picker::Alpha::Opaque);
                                    build_color_egui(ui, &mut options.paper_color.0, tr!("Paper"), egui::color_picker::Alpha::Opaque);
                                    build_color_egui(ui, &mut options.paper_highlight_color.0, tr!("Highlight"), egui::color_picker::Alpha::OnlyBlend);
                                    ui.label(tr!("Margins"));
                                    ui.indent("margins", |ui| {
                                        ui.horizontal(|ui| {
                                            ui.label(tr!("top"));
                                            ui.add(egui::DragValue::new(&mut options.margin.0).speed(0.1).range(0.0..=1000.0));
                                            ui.label(tr!("mm"));
                                        });
                                        ui.horizontal(|ui| {
                                            ui.label(tr!("left"));
                                            ui.add(egui::DragValue::new(&mut options.margin.1).speed(0.1).range(0.0..=1000.0));
                                            ui.label(tr!("mm"));
                                        });
                                        ui.horizontal(|ui| {
                                            ui.label(tr!("right"));
                                            ui.add(egui::DragValue::new(&mut options.margin.2).speed(0.1).range(0.0..=1000.0));
                                            ui.label(tr!("mm"));
                                        });
                                        ui.horizontal(|ui| {
                                            ui.label(tr!("bottom"));
                                            ui.add(egui::DragValue::new(&mut options.margin.3).speed(0.1).range(0.0..=1000.0));
                                            ui.label(tr!("mm"));
                                        });
                                    });
                                });
                            });
                        });

                        ui.horizontal_centered(|ui| {});
                        ui.with_layout(egui::Layout::top_down(egui::Align::TOP).with_cross_align(egui::Align::Center), |ui| {
                            if ui.button(tr!("Reset to UI defaults")).clicked() {
                                options.set_ui_defaults();
                            }
                        });
                    });
                });
        });

        res
    }

    fn build_modal_error_message_egui(&mut self, ui: &egui::Ui) {
        if let Some(error_message) = self.error_message.take() {
            let reply = do_modal_dialog_egui(
                ui,
                &tr!("Error"),
                "error",
                &error_message,
                None,
                Some(&tr!("OK")),
            );
            if !matches!(reply, ModalResult::Closed(_)) {
                self.error_message = Some(error_message);
            }
        }
    }

    fn build_modal_file_dialog_egui(&mut self, ui: &mut egui::Ui) {
        let Some(fd) = &mut self.file_dialog else {
            return;
        };

        let _backdrop = egui::Area::new(egui::Id::unique("dialog_backdrop")).show(ui, |ui| {
            ui.memory_mut(|mem| mem.set_modal_layer(ui.layer_id()));
            let rect = ui.content_rect();
            ui.set_min_size(rect.size());
            ui.painter()
                .rect_filled(rect, 0.0, egui::Color32::from_black_alpha(100));
        });

        let mut finish_file_dialog = false;
        let mut open = true;
        let modal_id = egui::Id::unique("file_dialog");
        egui::Window::new(&fd.title)
            .id(modal_id)
            .open(&mut open)
            .resizable(true)
            .collapsible(false)
            .default_size([920.0, 480.0])
            .show(ui, |ui| {
                // force this over the backdrop
                ui.move_to_top(ui.layer_id());

                let full_path = fd
                    .chooser
                    .selected_entry()
                    .map(|e| fd.chooser.path().join(&e.name));
                // The selected file has changed: cancel any previous thumbnail and start a new one
                if fd.preview_file != full_path {
                    // Cancel the previous load, if any
                    fd.thumbnail_cancellation_guard = None;
                    // Prepare the new file
                    fd.preview_file = full_path;

                    // Skip directories
                    if let Some(preview_file) = &fd.preview_file {
                        let ct = CancellationToken::default();
                        fd.thumbnail_cancellation_guard = Some(CancellationGuard(ct.clone()));
                        std::thread::spawn({
                            let preview_file = preview_file.clone();
                            let ctx = egui::Context::clone(ui);
                            let idle_tx = self.idle_tx.clone();
                            move || {
                                let image = load_thumbnail(&preview_file, &ct).ok();
                                let _ = idle_tx.send(Box::new(move |ctx, this| {
                                    if this.thumbnail_loaded_egui(ctx, preview_file, ct, image) {
                                        ctx.request_repaint();
                                    }
                                }));
                                ctx.request_repaint();
                            }
                        });
                    }
                }
                let chooser_options =
                    filechooser::UiParameters::new(&self.filechooser_atlas).with_preview(&fd.tex);
                let res = fd.chooser.do_ui(ui, chooser_options);

                match res {
                    filechooser::Output::Continue => {}
                    filechooser::Output::Cancel => {
                        finish_file_dialog = true;
                    }
                    filechooser::Output::Ok => {
                        let file_format = fd.chooser.active_filter();
                        let file = fd.chooser.full_path(filters::ext(file_format));
                        if let Some(path) = file.parent() {
                            path.clone_into(&mut self.last_path);
                        }
                        let action = if fd.action == FileAction::OpenCraft && fd.chooser.read_only()
                        {
                            FileAction::OpenCraftReadOnly
                        } else {
                            fd.action
                        };

                        // A confirmation dialog is shown if the user:
                        // * Tries to open a file that doesn't exist.
                        // * Tries to save a file that does exist.
                        match (action.is_save(), file.exists()) {
                            (true, true) | (false, false) => {
                                fd.confirm = Some(file);
                            }
                            _ => {
                                finish_file_dialog = true;
                                self.file_operation = Some(FileOperation::new_with_file_format(
                                    action,
                                    file,
                                    file_format,
                                ));
                            }
                        }
                    }
                }

                if let Some(confirm_name) = fd.confirm.take() {
                    let name = confirm_name
                        .file_name()
                        .unwrap_or_default()
                        .to_string_lossy();
                    let reply = if fd.action.is_save() {
                        do_modal_dialog_egui(
                            ui,
                            &tr!("Overwrite?"),
                            "FileDialogConfirm",
                            &tr!(
                                "The file '{}' already exists!\nWould you like to overwrite it?",
                                name
                            ),
                            Some(&tr!("Cancel")),
                            Some(&tr!("Continue")),
                        )
                    } else {
                        do_modal_dialog_egui(
                            ui,
                            &tr!("Error!"),
                            "FileDialogConfirm",
                            &tr!("The file '{}' doesn't exist!", name),
                            Some(&tr!("OK")),
                            None,
                        )
                    };
                    match reply {
                        ModalResult::Closed(true) => {
                            finish_file_dialog = true;
                            self.file_operation = Some(FileOperation::new_with_file_format(
                                fd.action,
                                confirm_name,
                                fd.chooser.active_filter(),
                            ));
                        }
                        ModalResult::Closed(false) => {}
                        _ => {
                            fd.confirm = Some(confirm_name);
                        }
                    }
                }
            });

        if finish_file_dialog || !open {
            self.file_dialog = None;
        }
    }

    fn build_modal_file_action_egui(&mut self, ui: &mut egui::Ui) {
        let Some(file_operation) = self.file_operation.take() else {
            return;
        };

        let modal_res = do_modal_dialog_egui(
            ui,
            &file_operation.action.title(),
            "wait",
            &tr!("Please, wait..."),
            None,
            None,
        );

        if matches!(modal_res, ModalResult::Idle) {
            let res = self.run_file_action(None, &file_operation);
            match res {
                Ok(()) => {}
                Err(e) => {
                    self.error_message = Some(format!("{e:?}"));
                }
            }
            ui.request_discard("file_operation");

            // consume the file_operation
            return;
        }

        self.file_operation = Some(file_operation);
    }
}

fn modifiers_egui(m: &egui::InputState) -> imgui::KeyMod {
    let mut r = imgui::KeyMod::empty();
    if m.modifiers.matches_any(egui::Modifiers::ALT) {
        r |= imgui::KeyMod::Alt;
    }
    if m.modifiers.matches_any(egui::Modifiers::COMMAND) {
        r |= imgui::KeyMod::Ctrl;
    }
    if m.modifiers.matches_any(egui::Modifiers::SHIFT) {
        r |= imgui::KeyMod::Shift;
    }
    if m.keys_down.contains(&egui::Key::SuperLeft) | m.keys_down.contains(&egui::Key::SuperRight) {
        r |= imgui::KeyMod::Super;
    }
    r
}

fn canvas3d_egui(ui: &mut egui::Ui, st: &mut Canvas3dStatus) {
    let scale = ui.pixels_per_point();
    let rect = ui.max_rect();
    let sense = ui.allocate_rect(rect, Sense::CLICK | Sense::HOVER | Sense::DRAG);
    let Some(mouse_pos) = ui.pointer_interact_pos() else {
        return;
    };
    let mouse_pos = scale * (mouse_pos - rect.min);
    let mut mouse_pos_on_drag = mouse_pos;

    let action = if sense.drag_started_by(egui::PointerButton::Primary) {
        Canvas3dAction::Dragging(MouseButton::Left)
    } else if sense.drag_started_by(egui::PointerButton::Secondary) {
        Canvas3dAction::Dragging(MouseButton::Right)
    } else if sense.drag_started_by(egui::PointerButton::Middle) {
        Canvas3dAction::Dragging(MouseButton::Middle)
    } else if sense.dragged() {
        // action as is
        st.action
    } else if sense.drag_stopped_by(egui::PointerButton::Primary) {
        Canvas3dAction::DragEnd(MouseButton::Left)
    } else if sense.drag_stopped_by(egui::PointerButton::Secondary) {
        Canvas3dAction::DragEnd(MouseButton::Right)
    } else if sense.drag_stopped_by(egui::PointerButton::Middle) {
        Canvas3dAction::DragEnd(MouseButton::Middle)
    } else if sense.is_pointer_button_down_on() {
        // We need the click action on button press, not on button release.
        // DearImGui used to do that, but egui does the other way around.
        // TODO: rewrite the logic to normalize that.
        let b = ui.input(|i| {
            if i.pointer.primary_down() {
                MouseButton::Left
            } else if i.pointer.secondary_down() {
                MouseButton::Right
            } else if i.pointer.middle_down() {
                MouseButton::Middle
            } else {
                MouseButton::Other(0)
            }
        });
        match st.action {
            Canvas3dAction::None | Canvas3dAction::Hovering => {
                let dbl_delay = ui.options(|o| o.input_options.max_double_click_delay);
                let elapsed = st.last_click.elapsed();
                st.last_click = Instant::now();
                if elapsed.as_secs_f64() < dbl_delay {
                    Canvas3dAction::DoubleClicked(b)
                } else {
                    Canvas3dAction::Clicked(b)
                }
            }
            _ => Canvas3dAction::Pressed(b),
        }
    } else {
        // no click, no press, no drag...
        // Only releases and hovers remain
        match st.action {
            Canvas3dAction::Pressed(b)
            | Canvas3dAction::Clicked(b)
            | Canvas3dAction::DoubleClicked(b) => Canvas3dAction::Released(b),
            _ => {
                if sense.hovered() {
                    Canvas3dAction::Hovering
                } else {
                    Canvas3dAction::None
                }
            }
        }
    };

    if let Canvas3dAction::Dragging(_) | Canvas3dAction::DragEnd(_) = action {
        if let Some(delta) = sense.total_drag_delta() {
            mouse_pos_on_drag -= scale * delta;
        }
    }

    *st = Canvas3dStatus {
        mouse_pos: vec2(mouse_pos.x, mouse_pos.y),
        mouse_pos_on_drag: vec2(mouse_pos_on_drag.x, mouse_pos_on_drag.y),
        action,
        last_click: st.last_click,
    };
}

fn load_image_from_memory_egui(data: &[u8]) -> Result<egui::ImageData> {
    let image = load_image_from_memory(data, false)?;
    let size = [image.width() as _, image.height() as _];
    //let image_buffer = image.to_rgba8();
    let pixels = image.as_flat_samples();
    let cimg = egui::ColorImage::from_rgba_unmultiplied(size, pixels.as_slice());

    Ok(cimg.into())
}

// Similar to a check-box but nicer to be added to a menu:
// * the tick mark is to the right
// * highlights are like those of a button, not a check
// * there is no check frame, only the tick mark
fn button_with_check<'a, const N: usize>(
    ui: &mut egui::Ui,
    checked: bool,
    atoms: impl egui::IntoAtoms<'a>,
    shortcuts: [&egui::KeyboardShortcut; N],
) -> egui::Response {
    let checkbox_id = egui::IdSalt::new("btn_checkbox_icon");
    let icon_size = egui::Vec2::splat(ui.spacing().icon_width);

    let mut atoms = atoms.into_atoms();
    atoms.push_right(egui::Atom::grow());
    if !shortcuts.is_empty() {
        let txt = shortcuts.map(|sc| ui.format_shortcut(sc)).join(", ");
        atoms.push_right(egui::WidgetText::weak(txt.into()));
    }
    atoms.push_right(egui::Atom::custom(checkbox_id, icon_size));

    let button = egui::Button::new(atoms);
    let atom_response = button.atom_ui(ui);

    if let Some(rect) = atom_response.rect(checkbox_id) {
        let visuals = ui.style().interact(&atom_response.response);
        if checked {
            let rect = rect.shrink(3.5);
            ui.painter().add(egui::Shape::line(
                vec![
                    egui::pos2(rect.left(), rect.center().y),
                    egui::pos2(rect.center().x, rect.bottom()),
                    egui::pos2(rect.right(), rect.top()),
                ],
                visuals.fg_stroke,
            ));
        }
    }
    atom_response.response
}

#[derive(Debug, Copy, Clone)]
enum OptionsResult {
    None,
    Ok,
    Cancel,
    Apply,
}

#[derive(Debug, Copy, Clone)]
enum ModalResult {
    FadeIn,
    Idle,
    Closed(bool),
}

fn do_modal_dialog_egui(
    ui: &egui::Ui,
    title: &str,
    id: &str,
    message: &str,
    cancel: Option<&str>,
    ok: Option<&str>,
) -> ModalResult {
    let mut res = ModalResult::FadeIn;
    let btn_width_id = ui.make_persistent_id(id);
    let mut btn_width = 100.0_f32;
    let mem_btn_width = ui.data(|d| d.get_temp(btn_width_id)).unwrap_or(0.0_f32);

    let modal_id = egui::Id::unique(id);
    let modal = egui::Modal::new(modal_id)
        .frame(egui::Frame::popup(ui.style()).inner_margin(0.0))
        .show(ui, |ui| {
            ui.set_width(350.0);
            if ui.opacity() == 1.0 {
                res = ModalResult::Idle;
            }
            egui::Frame::NONE
                .fill(ui.visuals().faint_bg_color)
                .inner_margin(egui::Margin::symmetric(8, 6))
                .show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    egui::Label::new(egui::WidgetText::from(title).heading().strong()).ui(ui);
                });

            egui::Frame::NONE
                .inner_margin(ui.style().spacing.menu_margin)
                .show(ui, |ui| {
                    ui.label(message);

                    ui.horizontal(|ui| {
                        if let Some(cancel) = cancel {
                            let rb = egui::Button::new(cancel)
                                .min_size(egui::Vec2::new(mem_btn_width, 0.0))
                                .ui(ui);
                            btn_width = btn_width.max(rb.rect.width());
                            if rb.clicked() {
                                res = ModalResult::Closed(false);
                            }
                        }
                        if let Some(ok) = ok {
                            let rb = egui::Button::new(ok)
                                .min_size(egui::Vec2::new(mem_btn_width, 0.0))
                                .ui(ui);
                            btn_width = btn_width.max(rb.rect.width());
                            if rb.clicked() || ui.input_mut(|i| i.consume_shortcut(&SHORTCUT_OK)) {
                                res = ModalResult::Closed(true);
                            }
                        }
                    });
                });
        });

    // Don't allow the backdrop to close the modal
    if !modal.backdrop_response.clicked() && modal.should_close() {
        res = ModalResult::Closed(cancel.is_none());
    }
    if matches!(res, ModalResult::Closed(_)) {
        ui.data_mut(|d| d.remove_temp::<f32>(btn_width_id));
    } else {
        ui.data_mut(|d| d.insert_temp(btn_width_id, btn_width));
    }
    res
}

fn collapsing_header<'a>(
    ui: &mut egui::Ui,
    id: &str,
    frame: bool,
    title: impl egui::IntoAtoms<'a>,
    default_open: bool,
    build_body: impl FnOnce(&mut egui::Ui),
) {
    let salt = egui::IdSalt::new(id);
    let id = ui.scope_id().with_salt(salt);
    let mut state = egui::containers::collapsing_header::CollapsingState::load_with_default_open(
        ui,
        id,
        default_open,
    );
    let w = ui.available_width();
    let icon_size = egui::Vec2::splat(ui.spacing().icon_width_inner);
    let bres = egui::Button::new((
        egui::Atom::custom(salt, icon_size),
        title,
        egui::Atom::grow(),
    ))
    .min_size(egui::vec2(w, 0.0))
    .frame(frame)
    .corner_radius(0.0)
    .atom_ui(ui);

    if bres.clicked() {
        state.toggle(ui);
    }

    if let Some(icon_rect) = bres.rect(salt) {
        let icon_res = bres.response.clone().with_new_rect(icon_rect);
        egui::collapsing_header::paint_default_icon(ui, state.openness(ui), &icon_res);
    }
    state.show_body_indented(&bres, ui, build_body);
}

fn color_to_srgb(c: Color) -> egui::Color32 {
    egui::Color32::from_rgba_unmultiplied(
        (c.r as f32 * 255.0).round().clamp(0.0, 255.0) as u8,
        (c.g as f32 * 255.0).round().clamp(0.0, 255.0) as u8,
        (c.b as f32 * 255.0).round().clamp(0.0, 255.0) as u8,
        (c.a as f32 * 255.0).round().clamp(0.0, 255.0) as u8,
    )
}

fn color_from_srgb(c: egui::Color32) -> Color {
    let [r, g, b, a] = c.to_srgba_unmultiplied();
    Color::new(
        r as f32 / 255.0,
        g as f32 / 255.0,
        b as f32 / 255.0,
        a as f32 / 255.0,
    )
}

fn build_color_egui(
    ui: &mut egui::Ui,
    color: &mut Color,
    label: String,
    alpha: egui::color_picker::Alpha,
) {
    ui.horizontal(|ui| {
        ui.label(label);
        let mut c = color_to_srgb(*color);
        egui::color_picker::color_edit_button_srgba(ui, &mut c, alpha);
        *color = color_from_srgb(c);
    });
}

fn build_line_config_egui(ui: &mut egui::Ui, line: &mut LineConfig, label: String, units: String) {
    ui.horizontal(|ui| {
        ui.label(label);
        let mut c = color_to_srgb(line.color);
        egui::color_picker::color_edit_button_srgba(
            ui,
            &mut c,
            egui::color_picker::Alpha::OnlyBlend,
        );
        line.color = color_from_srgb(c);
        ui.add(
            egui::DragValue::new(&mut line.thick)
                .speed(0.1)
                .range(0.0..=25.0),
        );
        ui.label(units);
    });
}

fn edit_with_memo<V>(
    ui: &mut egui::Ui,
    memo_id: impl egui::AsIdSalt,
    value: &mut V,
    format: impl FnOnce(&V) -> String,
    parse: impl FnOnce(&mut V, &str),
) {
    let id = ui.make_persistent_id(memo_id);
    let mut data: String = ui.data(|d| d.get_temp(id)).unwrap_or_else(|| format(value));
    let res = ui.text_edit_singleline(&mut data);
    if res.changed() {
        parse(value, &data);
        ui.data_mut(|d| d.insert_temp(id, data));
    }
    if res.lost_focus() {
        ui.data_mut(|d| d.remove_temp::<String>(id));
    }
}
