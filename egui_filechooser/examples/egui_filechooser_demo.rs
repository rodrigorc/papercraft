//! Demo for the egui port of `easy-imgui-filechooser`.
//!
//! Run with:
//!
//! ```sh
//! cargo run --example egui_filechooser_demo
//! ```

#[allow(dead_code)]
#[path = "../src/egui_filechooser/mod.rs"]
mod egui_filechooser;

use eframe::egui;
use egui_filechooser as filechooser;
use filechooser::{DirEnum, FileChooserD};

fn main() -> eframe::Result {
    if let Some(locale) = sys_locale::get_locale() {
        filechooser::set_locale(&locale);
    }

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([900.0, 650.0])
            .with_title("egui-filechooser example"),
        ..Default::default()
    };
    eframe::run_native(
        "egui-filechooser example",
        options,
        Box::new(|cc| Ok(Box::new(App::new(cc)))),
    )
}

type WndChooser = FileChooserD<Box<dyn filechooser::DynDirEnum>>;

struct App {
    atlas: filechooser::CustomAtlas,
    of_wnd: Option<WndChooser>,
    of_popup: Option<filechooser::FileChooser>,
    show_window: bool,
    show_popup: bool,
    last_result: Option<String>,
}

impl App {
    fn add_filters<D: DirEnum>(of: &mut FileChooserD<D>) {
        of.add_filter(filechooser::Filter {
            id: filechooser::FilterId(-1),
            text: "Zip".to_string(),
            globs: vec![filechooser::Pattern::new("*.zip").unwrap()],
        });
        of.add_filter(filechooser::Filter {
            id: filechooser::FilterId(0),
            text: "Text".to_string(),
            globs: vec![filechooser::Pattern::new("*.txt").unwrap()],
        });
        of.add_filter(filechooser::Filter {
            id: filechooser::FilterId(1),
            text: "Image".to_string(),
            globs: vec![
                filechooser::Pattern::new("*.png").unwrap(),
                filechooser::Pattern::new("*.jpg").unwrap(),
            ],
        });
        of.add_filter(filechooser::Filter {
            id: filechooser::FilterId(2),
            text: "All".to_string(),
            globs: vec![],
        });
    }

    fn chooser_with_zip() -> WndChooser {
        let mut of = FileChooserD::with_dir_enum(filechooser::box_dir_enum(
            filechooser::FileSystemDirEnumWithZip::new(),
        ));
        of.add_flags(filechooser::Flags::SHOW_READ_ONLY);
        Self::add_filters(&mut of);
        of
    }

    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        App {
            atlas: filechooser::build_custom_atlas(&cc.egui_ctx),
            of_wnd: Some(Self::chooser_with_zip()),
            of_popup: None,
            show_window: true,
            show_popup: false,
            last_result: None,
        }
    }

    fn toggle_window(&mut self) {
        if self.show_window {
            self.show_window = false;
            self.of_wnd = None;
        } else {
            let mut of = Self::chooser_with_zip();
            of.add_flags(filechooser::Flags::MUST_EXIST);
            self.of_wnd = Some(of);
            self.show_window = true;
        }
    }

    fn toggle_popup(&mut self) {
        if self.show_popup {
            self.show_popup = false;
            self.of_popup = None;
        } else {
            let mut of = filechooser::FileChooser::new();
            Self::add_filters(&mut of);
            self.of_popup = Some(of);
            self.show_popup = true;
        }
    }

    fn filter_extension<D: DirEnum>(of: &FileChooserD<D>) -> Option<&'static str> {
        match of.active_filter() {
            Some(filechooser::FilterId(0)) => Some("txt"),
            Some(filechooser::FilterId(1)) => Some("png"),
            _ => None,
        }
    }

    fn main_ui(&mut self, ui: &mut egui::Ui) {
        let (f5, f6) = ui.input(|i| (i.key_pressed(egui::Key::F5), i.key_pressed(egui::Key::F6)));

        egui::Window::new("Test")
            .resizable(false)
            .show(ui.ctx(), |ui| {
                if ui.button("Window (F5)").clicked() || f5 {
                    self.toggle_window();
                }
                if ui.button("Pop-up (F6)").clicked() || f6 {
                    self.toggle_popup();
                }
                if let Some(result) = &self.last_result {
                    ui.separator();
                    ui.label(result);
                }
            });
    }

    fn windows_ui(&mut self, ctx: &egui::Context) {
        if self.show_window {
            let mut open = self.show_window;
            let mut close = false;
            egui::Window::new("Select file...")
                .open(&mut open)
                .resizable(true)
                .default_size([720.0, 480.0])
                .show(ctx, |ui| {
                    if let Some(of_wnd) = &mut self.of_wnd {
                        let res = of_wnd.do_ui(ui, &self.atlas);
                        match res {
                            filechooser::Output::Continue => {}
                            filechooser::Output::Cancel => {
                                close = true;
                            }
                            filechooser::Output::Ok => {
                                let ext = Self::filter_extension(of_wnd);
                                let path = of_wnd.full_path(ext);
                                close = true;
                                let analyzed =
                                    filechooser::FileSystemDirEnumWithZip::analyze(&path);
                                self.last_result = Some(format!("Window: {path:?}\n{analyzed:?}"));
                                println!("{of_wnd:?}\n{analyzed:?}");
                            }
                        }
                    }
                });
            if !open || close {
                self.show_window = false;
                self.of_wnd = None;
            }
        }

        if self.show_popup {
            let mut open = self.show_popup;
            let mut close = false;
            egui::Window::new("Pop-up file...")
                .open(&mut open)
                .resizable(true)
                .default_size([720.0, 480.0])
                .show(ctx, |ui| {
                    if let Some(of_popup) = &mut self.of_popup {
                        let res = of_popup.do_ui(ui, &self.atlas);
                        match res {
                            filechooser::Output::Continue => {}
                            filechooser::Output::Cancel => {
                                close = true;
                            }
                            filechooser::Output::Ok => {
                                let ext = Self::filter_extension(of_popup);
                                let path = of_popup.full_path(ext);
                                self.last_result = Some(format!("Pop-up: {path:?}"));
                                println!("{of_popup:?}\n{path:?}");
                                close = true;
                            }
                        }
                    }
                });
            if !open || close {
                self.show_popup = false;
                self.of_popup = None;
            }
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        egui::CentralPanel::default().show(ui, |ui| self.main_ui(ui));
        self.windows_ui(ui.ctx());
    }
}
