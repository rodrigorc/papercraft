/*!
 * A FileChooser widget for [`egui`].
 *
 * This is a port of the `easy-imgui-filechooser` crate. It does not create a
 * window or a popup by itself; it is up to the caller to put it in a proper
 * place (a window, a popup, a panel, ...).
 *
 * The public API follows the original crate, but uses egui types and
 * conventions where the two toolkits differ. In particular, the icon atlas is
 * built from an [`egui::Context`] instead of an ImGui font atlas, and
 * [`FileChooserD::do_ui`] takes a `&mut egui::Ui`.
 */

use bytesize::ByteSize;
use egui::{Align, IntoAtoms, Layout, RichText, Sense, TextStyle, Vec2};
use egui_extras::{Column, TableBuilder};
pub use glob::{self, Pattern};
use image::DynamicImage;
use std::io::Result;
use std::{
    borrow::Cow,
    ffi::{OsStr, OsString},
    fs::DirEntry,
    path::{Component, Path, PathBuf},
};
use time::OffsetDateTime;
use tr::tr;

/// Sets the language for this widget.
///
/// The original crate shipped its own `.po` translations. For now this port
/// keeps the same entry point, but the strings are shown in English. The call
/// can be wired to papercraft's translation catalogue when the module is
/// integrated.
pub fn set_locale(_locale: &str) {}

/// Trait to customize the filesystem view.
pub trait DirEnum {
    /// The roots of the filesystem, if more than one.
    ///
    /// If not empty FileChooser will show a virtual directory with all
    /// available roots. It should return entries of type
    /// [`FileEntryKind::Root`].
    ///
    /// In Windows, the roots are the drive letters: C:, D:...
    /// In normal systems, just return an empty iterator, and it will use the
    /// regular `/` as root.
    fn roots(&self) -> impl Iterator<Item = FileEntry>;
    /// Read the entries of a directory.
    fn read_dir<'s>(
        &'s self,
        path: &Path,
    ) -> std::io::Result<impl Iterator<Item = FileEntry> + use<'s, Self>>;
    /// Converts the given path to an absolute one.
    ///
    /// This is used to enumerate the parent directories if you start with a
    /// relative path.
    fn absolute(&self, path: &Path) -> std::io::Result<PathBuf>;
}

/// `DirEnum` is not object safe, to be able to use a type-erased dyn object,
/// use this instead.
///
/// You can convert one into the other using [`box_dir_enum`].
pub trait DynDirEnum {
    fn dyn_roots(&self) -> Box<dyn Iterator<Item = FileEntry> + '_>;
    fn dyn_read_dir<'s>(
        &'s self,
        path: &Path,
    ) -> std::io::Result<Box<dyn Iterator<Item = FileEntry> + 's>>;
    fn dyn_absolute(&self, path: &Path) -> std::io::Result<PathBuf>;
}

impl<T> DirEnum for T
where
    T: AsRef<dyn DynDirEnum>,
{
    fn roots(&self) -> impl Iterator<Item = FileEntry> {
        self.as_ref().dyn_roots()
    }
    fn read_dir<'s>(
        &'s self,
        path: &Path,
    ) -> std::io::Result<impl Iterator<Item = FileEntry> + use<'s, T>> {
        self.as_ref().dyn_read_dir(path)
    }
    fn absolute(&self, path: &Path) -> std::io::Result<PathBuf> {
        self.as_ref().dyn_absolute(path)
    }
}

impl<T: DirEnum> DynDirEnum for T {
    fn dyn_roots(&self) -> Box<dyn Iterator<Item = FileEntry> + '_> {
        Box::new(self.roots())
    }
    fn dyn_read_dir<'s>(
        &'s self,
        path: &Path,
    ) -> std::io::Result<Box<dyn Iterator<Item = FileEntry> + 's>> {
        Ok(Box::new(self.read_dir(path)?))
    }
    fn dyn_absolute(&self, path: &Path) -> std::io::Result<PathBuf> {
        self.absolute(path)
    }
}

/// Boxes a type that implements [`DirEnum`], erasing its type.
///
/// The returning type also implements `DirEnum`.
pub fn box_dir_enum(t: impl DirEnum + 'static) -> Box<dyn DynDirEnum> {
    Box::new(t)
}

mod zipdirenum;
#[allow(unused_imports)]
pub use zipdirenum::{FileSystemDirEnumWithZip, ZipAnalyzeResult, ZipDirEnum};

/// The default implementation of [`DirEnum`].
///
/// Enumerates regular entries in the filesystem.
#[derive(Default)]
pub struct FileSystemDirEnum;

impl DirEnum for FileSystemDirEnum {
    #[cfg(not(target_os = "windows"))]
    fn roots(&self) -> impl Iterator<Item = FileEntry> {
        std::iter::empty()
    }
    #[cfg(target_os = "windows")]
    fn roots(&self) -> impl Iterator<Item = FileEntry> {
        struct Roots {
            drives: u32,
            letter: u8,
        }
        impl Iterator for Roots {
            type Item = FileEntry;

            fn next(&mut self) -> Option<FileEntry> {
                while self.letter < 26 {
                    // A .. Z
                    let bit = 1 << self.letter;
                    let drive = char::from(b'A' + self.letter);
                    self.letter += 1;
                    if (self.drives & bit) != 0 {
                        return Some(FileEntry {
                            name: format!("{}:\\", drive).into(),
                            kind: FileEntryKind::Root,
                            size: None,
                            modified: None,
                            hidden: false,
                        });
                    }
                }
                None
            }
        }
        // Ask the OS which drive letters exist instead of probing each one.
        // Probing can block for a long time on network drives, floppy drives,
        // CD-ROMs, encrypted volumes, etc.
        let drives = unsafe { windows::Win32::Storage::FileSystem::GetLogicalDrives() };
        Roots { drives, letter: 0 }
    }

    fn read_dir<'s>(
        &'s self,
        path: &Path,
    ) -> std::io::Result<impl Iterator<Item = FileEntry> + use<'s>> {
        let rd = path.read_dir()?;
        Ok(rd.filter_map(|e| {
            let e = e.ok()?;
            Some(FileEntry::new(&e))
        }))
    }
    fn absolute(&self, path: &Path) -> std::io::Result<PathBuf> {
        std::path::absolute(path)
    }
}

/// The default `FileChooser` type.
pub type FileChooser = FileChooserD<FileSystemDirEnum>;

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
struct SortSpec {
    index: usize,
    direction: SortDirection,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum SortDirection {
    Ascending,
    Descending,
}

/// Main widget to create a file chooser.
///
/// Create one of these when the widget is opened, and then call
/// [`FileChooserD::do_ui`] for each frame.
pub struct FileChooserD<D: DirEnum> {
    dir_enum: D,
    path: PathBuf,
    flags: Flags,
    entries: Vec<FileEntry>,
    selected: Option<usize>,
    sort_specs: Vec<SortSpec>,
    sort_dirty: bool,
    visible_dirty: bool,
    scroll_dirty: bool,
    path_dirty: bool,
    focus_file_name: bool,
    show_hidden: bool,
    popup_dirs: Vec<(PathBuf, bool)>,
    search_term: String,
    file_name: OsString,
    // Index in `filters`. If that is empty, this is unused.
    active_filter_idx: usize,
    filters: Vec<Filter>,
    read_only: bool,
    visible_entries: Vec<usize>,
}

/// The output of calling [`FileChooserD::do_ui`] each frame.
pub enum Output {
    /// The widget is still opened.
    ///
    /// Usually you will keep calling `do_ui` unless you have other means of
    /// closing it.
    Continue,
    /// The widget wants to be closed, or failed scanning the directory.
    ///
    /// You could ignore it, but usually there is no reason to do that.
    Cancel,
    /// The widget wants to accept a file.
    ///
    /// You can check if the selection is acceptable and decide to close or not
    /// close it as you see appropriate.
    Ok,
}

impl<D: DirEnum> std::fmt::Debug for FileChooserD<D> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FileChooser")
            .field("path", &self.path())
            .field("file_name", &self.file_name())
            .field("active_filter", &self.active_filter())
            .field("read_only", &self.read_only())
            .finish()
    }
}

/// Kind of entry in the filesystem.
///
/// It affects the icon and behavior.
#[allow(dead_code)]
#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum FileEntryKind {
    /// Used for the `..` present in most directories.
    Parent,
    /// It is a directory, not a file.
    Directory,
    /// It is a regular file.
    File,
    /// Entry from the [`DirEnum::roots`] function.
    Root,
}

/// An entry in a directory.
#[derive(Debug)]
pub struct FileEntry {
    /// The name of the entry.
    pub name: OsString,
    /// The type of entry.
    pub kind: FileEntryKind,
    /// The size of the entry in bytes, if known.
    pub size: Option<u64>,
    /// The last modified time of the entry, if known.
    pub modified: Option<OffsetDateTime>,
    /// Whether this entry is considered hidden.
    pub hidden: bool,
}

/// An identifier for the filter.
///
/// This is given back in [`Output::Ok`] so you can identify the active filter,
/// if you need it.
/// You can use the same value for several filters, if you want.
#[derive(Debug, Default, Copy, Clone, PartialEq, Eq, Hash)]
pub struct FilterId(pub i32);

/// An entry in the "File filter" combo box.
#[derive(Default, Debug, Clone)]
pub struct Filter {
    /// The identifier of the filter.
    ///
    /// That of the active filter will be returned in [`Output::Ok`].
    pub id: FilterId,
    /// The text shown in the combo box.
    pub text: String,
    /// A list of glob patterns for this filter.
    ///
    /// An empty list means "any file".
    /// Normal patterns are of the form `"*.txt"`, but you may write anything
    /// you want. They are case-insensitive.
    pub globs: Vec<Pattern>,
}

impl Filter {
    /// Checks whether a file name matches this filter.
    pub fn matches(&self, name: impl AsRef<OsStr>) -> bool {
        let name = name.as_ref().to_string_lossy();
        let opts = glob::MatchOptions {
            case_sensitive: false,
            ..Default::default()
        };
        // An empty globs list equals "*", ie, everything.
        self.globs.is_empty() || self.globs.iter().any(|glob| glob.matches_with(&name, opts))
    }
}

bitflags::bitflags! {
    /// Flags that modify the default behavior of the `FileChooser`.
    pub struct Flags: u32 {
        /// Shows the "Read only" check.
        const SHOW_READ_ONLY = 1;
        /// Doesn't allow to select a non-existing file.
        const MUST_EXIST = 2;
    }
}

impl<D: DirEnum + Default> Default for FileChooserD<D> {
    fn default() -> Self {
        FileChooserD::with_dir_enum(D::default())
    }
}

impl<D: DirEnum + Default> FileChooserD<D> {
    /// Creates a `FileChooser` dialog with default options.
    pub fn new() -> Self {
        Self::default()
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum ApplicablePathRes {
    Directory,
    ExistingFile,
    NewEntry,
    Forbidden,
}

impl<D: DirEnum> FileChooserD<D> {
    /// Creates a new `FileChooser` with the given `DirEnum`.
    pub fn with_dir_enum(dir_enum: D) -> FileChooserD<D> {
        FileChooserD {
            dir_enum,
            path: PathBuf::default(),
            flags: Flags::empty(),
            entries: Vec::new(),
            selected: None,
            sort_specs: vec![SortSpec {
                index: 1,
                direction: SortDirection::Ascending,
            }],
            sort_dirty: false,
            visible_dirty: true,
            scroll_dirty: false,
            path_dirty: false,
            focus_file_name: true,
            show_hidden: false,
            popup_dirs: Vec::new(),
            search_term: String::new(),
            file_name: OsString::new(),
            active_filter_idx: 0,
            filters: Vec::new(),
            read_only: false,
            visible_entries: Vec::new(),
        }
    }
    /// Adds the given option flags.
    pub fn add_flags(&mut self, flags: Flags) {
        self.flags |= flags;
    }
    /// Removes the given option flags.
    pub fn remove_flags(&mut self, flags: Flags) {
        self.flags &= !flags;
    }
    /// Changes the current visible directory.
    ///
    /// By default it will be the current working directory (".").
    pub fn set_path(&mut self, path: impl AsRef<Path>) -> Result<()> {
        let path = self.dir_enum.absolute(path.as_ref())?;
        self.selected = None;
        // Reuse the entries memory.
        let mut entries = std::mem::take(&mut self.entries);
        entries.clear();
        let mut add_entry = |entry: FileEntry| {
            if self.file_name == entry.name {
                self.selected = Some(entries.len());
            }
            entries.push(entry);
        };

        match path.parent() {
            Some(t) if !t.as_os_str().is_empty() => {
                add_entry(FileEntry::dot_dot());
            }
            _ => {}
        }

        for fe in self.dir_enum.read_dir(&path)? {
            add_entry(fe);
        }
        self.path = path;
        self.entries = entries;
        self.sort_dirty = true;
        self.visible_dirty = true;
        self.scroll_dirty = true;
        self.path_dirty = true;
        self.popup_dirs.clear();
        self.search_term.clear();
        Ok(())
    }

    /// Changes the typed file name.
    ///
    /// By default it is empty.
    pub fn set_file_name(&mut self, file_name: impl AsRef<OsStr>) {
        self.file_name = file_name.as_ref().to_owned();

        if !self.file_name.is_empty() {
            // Select the better matching filter.
            for (i_f, f) in self.filters.iter().enumerate() {
                if f.matches(&self.file_name) {
                    self.active_filter_idx = i_f;
                    break;
                }
            }
            // Select the better matching entry.
            for (i_entry, entry) in self.entries.iter().enumerate() {
                if entry.name == self.file_name {
                    self.selected = Some(i_entry);
                    break;
                }
            }
        }
    }

    /// Gets the current showing directory.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Gets the selected entry, if any.
    pub fn selected_entry(&self) -> Option<&FileEntry> {
        let i_sel = self.selected?;
        Some(&self.entries[i_sel])
    }

    /// Gets the current file name.
    ///
    /// To get the final selection it is usually better to use
    /// [`FileChooserD::full_path`]. This is more useful for interactive things,
    /// such as previews.
    pub fn file_name(&self) -> &OsStr {
        // If the selected item matches the typed name (not counting lossy
        // bits), then use the original entry.name, that will better represent
        // the original OsString, and likely the user intent.
        // This is important only if the file has non-UTF-8 sequences.
        if let Some(entry) = self.selected_entry()
            && entry.kind == FileEntryKind::File
            && self.file_name == *entry.name.to_string_lossy()
        {
            return &entry.name;
        }
        &self.file_name
    }

    /// Gets the current active filter, if any.
    ///
    /// It is None only if no filters have been added.
    pub fn active_filter(&self) -> Option<FilterId> {
        if self.filters.is_empty() {
            None
        } else {
            Some(self.filters[self.active_filter_idx].id)
        }
    }
    /// Sets the current active filter.
    ///
    /// Adding filters can change the active filter, so for best results do
    /// this after all filters have been added.
    pub fn set_active_filter(&mut self, filter_id: FilterId) {
        if let Some(p) = self.filters.iter().position(|f| f.id == filter_id) {
            self.active_filter_idx = p;
            self.visible_dirty = true;
        }
    }
    /// Gets the status of the read-only check box.
    /// If the SHOW_READ_ONLY flag is not specified, it will return `false`.
    pub fn read_only(&self) -> bool {
        self.read_only
    }
    /// Combine `path + file_name` and optionally an extension.
    ///
    /// The `default_extension` will only be used if `file_name` has no
    /// extension of its own, and it doesn't exist in disk. This is useful if
    /// you want to set a default extension depending on the active filter.
    pub fn full_path(&self, default_extension: Option<&str>) -> PathBuf {
        let (mut res, exists) = self.applicable_path();
        if let (None, Some(new_ext), ApplicablePathRes::NewEntry) =
            (res.extension(), default_extension, exists)
        {
            res.set_extension(new_ext);
        }
        res
    }

    /// Adds a filter to the list of filters.
    pub fn add_filter(&mut self, filter: Filter) {
        self.filters.push(filter);
        if !self.file_name.is_empty()
            && !self.filters[self.active_filter_idx].matches(&self.file_name)
        {
            // The filter just inserted.
            if self.filters.last().unwrap().matches(&self.file_name) {
                self.active_filter_idx = self.filters.len() - 1;
            }
        }
        self.visible_dirty = true;
    }

    /// Draws the widget in the current frame.
    ///
    /// `params` is a [`UiParameters`] value that contains additional parameters
    /// for the UI. The only mandatory parameter is the [`CustomAtlas`]. If you
    /// just want this one, you can pass a `&CustomAtlas` directly.
    pub fn do_ui<'a, Params, Preview>(&mut self, ui: &mut egui::Ui, params: Params) -> Output
    where
        Params: Into<UiParameters<'a, Preview>>,
        Preview: PreviewBuilder<D>,
    {
        if self.path.as_os_str().is_empty() && self.entries.is_empty() {
            let res = self.set_path(".");
            if res.is_err() {
                return Output::Cancel;
            }
        }

        let UiParameters { atlas, mut preview } = params.into();
        let mut next_path = None;
        let mut output = Output::Continue;

        egui::Panel::top("top").show(ui, |ui| {
            self.path_bar_ui(ui, atlas, &mut next_path);
            self.search_bar_ui(ui, atlas);
        });
        egui::Panel::bottom("bottom").show(ui, |ui| {
            self.file_name_ui(ui);
            self.buttons_ui(ui, &mut output);
        });

        let preview_width = preview.width().max(0.0);
        if preview_width > 0.0 {
            egui::Panel::right("preview")
                .resizable(false)
                .exact_size(preview_width)
                .show(ui, |ui| {
                    preview.do_ui(ui, self);
                });
        }

        egui::CentralPanel::no_frame().show(ui, |ui| {
            self.table_ui(ui, atlas, &mut next_path, &mut output);
        });

        if let Some(next_path) = next_path {
            let _ = self.set_path(next_path);
            // Changing the directory deletes the typed name, because it is
            // usually the directory itself, no longer useful.
            self.set_file_name("");
        }

        output
    }

    fn path_bar_ui(
        &mut self,
        ui: &mut egui::Ui,
        atlas: &CustomAtlas,
        next_path: &mut Option<PathBuf>,
    ) {
        let pieces = self.path_pieces();
        let roots: Vec<FileEntry> = self.dir_enum.roots().collect();
        let has_roots = !roots.is_empty();
        let scroll_to_end = std::mem::take(&mut self.path_dirty);
        let icon_size = icon_size(ui);
        let mut roots_clicked = false;
        let mut clicked_path = None;

        egui::ScrollArea::horizontal()
            .id_salt("filechooser_path")
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 2.0;

                    if has_roots
                        && atlas
                            .icon_button(ui, Icon::MyPc, false, icon_size)
                            .clicked()
                    {
                        roots_clicked = true;
                    }

                    for (piece, full_path) in &pieces {
                        let response = {
                            let old_padding = std::mem::replace(
                                &mut ui.spacing_mut().button_padding,
                                egui::vec2(4.0, 1.0),
                            );
                            let response = ui.add(egui::Button::new(piece.as_str()));
                            ui.spacing_mut().button_padding = old_padding;
                            response
                        };
                        if response.clicked() {
                            clicked_path = Some(full_path.clone());
                        }
                        if response.secondary_clicked() {
                            self.popup_dirs = self.sibling_dirs(full_path);
                        }
                        if !self.popup_dirs.is_empty() {
                            response.context_menu(|ui| {
                                for (dir, selected) in &self.popup_dirs {
                                    let name = dir.file_name().unwrap_or_else(|| dir.as_os_str());
                                    let text = name.to_string_lossy();
                                    if ui
                                        .add(egui::Button::new(text.as_ref()).selected(*selected))
                                        .clicked()
                                    {
                                        *next_path = Some(dir.clone());
                                        ui.close();
                                    }
                                }
                            });
                        }
                    }

                    if scroll_to_end {
                        ui.scroll_to_cursor(Some(Align::RIGHT));
                    }
                });
            });

        if roots_clicked {
            self.entries = roots;
            self.path = PathBuf::default();
            self.selected = None;
            self.sort_dirty = true;
            self.visible_dirty = true;
            self.scroll_dirty = true;
            self.popup_dirs.clear();
            self.search_term.clear();
        } else if let Some(path) = clicked_path {
            *next_path = Some(path);
        }
    }

    fn search_bar_ui(&mut self, ui: &mut egui::Ui, atlas: &CustomAtlas) {
        ui.horizontal(|ui| {
            let hidden_width_id = ui.make_persistent_id("hidden_width");
            let hidden_width = ui
                .data(|d| d.get_temp::<f32>(hidden_width_id))
                .unwrap_or(0.0);

            ui.label(tr!("Search"));
            let search_width = (ui.available_width() - hidden_width).max(0.0);
            let response = ui.add_sized(
                [search_width, ui.available_height()],
                egui::TextEdit::singleline(&mut self.search_term),
            );
            if response.changed() {
                self.visible_dirty = true;
            }

            let icon_size = icon_size(ui);
            let hidden_res = atlas.icon_button(ui, Icon::Hidden, self.show_hidden, icon_size);
            if hidden_res.clicked() {
                self.show_hidden.toggle();
                self.visible_dirty = true;
            }
            let hidden_width = hidden_res.rect.width();
            ui.data_mut(|d| d.insert_temp(hidden_width_id, hidden_width));
        });
    }

    fn table_ui(
        &mut self,
        ui: &mut egui::Ui,
        atlas: &CustomAtlas,
        next_path: &mut Option<PathBuf>,
        output: &mut Output,
    ) {
        if self.sort_dirty {
            self.sort_dirty = false;
            let specs = self.sort_specs.clone();
            self.resort_entries(&specs);
        }
        if self.visible_dirty {
            self.visible_dirty = false;
            self.scroll_dirty = true;
            self.recompute_visible_entries();
        }

        let row_height = table_row_height(ui);
        let icon_width = row_height;
        let header_height = row_height;

        let selected_visible = self
            .selected
            .and_then(|sel| self.visible_entries.iter().position(|&i| i == sel));
        let scroll_to_row = if self.scroll_dirty {
            self.scroll_dirty = false;
            selected_visible
        } else {
            None
        };

        let mut sort_click = None;
        let selected = self.selected;
        let shift = ui.input(|i| i.modifiers.shift);

        ui.visuals_mut().table.column_stroke = ui.visuals().widgets.noninteractive.bg_stroke;
        ui.style_mut().interaction.selectable_labels = false;

        let mut table = TableBuilder::new(ui)
            .id_salt("filechooser_table")
            .striped(true)
            .resizable(false)
            .cell_layout(Layout::left_to_right(Align::Center))
            .sense(Sense::click())
            .auto_shrink([true, true])
            .column(Column::exact(icon_width).resizable(false))
            .column(Column::remainder().clip(true).at_least(80.0))
            .column(Column::auto())
            .column(Column::auto());

        if let Some(row) = scroll_to_row {
            table = table.scroll_to_row(row, Some(Align::Center));
        }

        table
            .header(header_height, |mut header| {
                for (index, text) in [
                    (0usize, String::new()),
                    (1usize, tr!("Name")),
                    (2usize, tr!("Size")),
                    (3usize, tr!("Modified")),
                ] {
                    header.col(|ui| {
                        let mut label = RichText::new(text).strong().into_atoms();
                        if let Some(spec) = self.sort_specs.iter().find(|s| s.index == index) {
                            label.push_right(match spec.direction {
                                SortDirection::Ascending => " ▲",
                                SortDirection::Descending => " ▼",
                            });
                        }
                        // Fill the whole header cell so clicking anywhere sorts.
                        let resp = ui.add_sized(
                            ui.available_size(),
                            egui::Button::new(label)
                                .frame(false)
                                .wrap_mode(egui::TextWrapMode::Truncate),
                        );
                        if resp.clicked() {
                            sort_click = Some((index, shift));
                        }
                    });
                }
            })
            .body(|body| {
                body.rows(row_height, self.visible_entries.len(), |mut row| {
                    let row_index = row.index();
                    let i_entry = self.visible_entries[row_index];
                    let (name, kind, size, modified) = {
                        let entry = &self.entries[i_entry];
                        (entry.name.clone(), entry.kind, entry.size, entry.modified)
                    };

                    let is_selected = selected == Some(i_entry);
                    row.set_selected(is_selected);

                    let icon = match kind {
                        FileEntryKind::Parent => Icon::Parent,
                        FileEntryKind::Directory => Icon::Folder,
                        FileEntryKind::File => Icon::File,
                        FileEntryKind::Root => Icon::MyPc,
                    };
                    row.col(|ui| {
                        ui.with_layout(
                            Layout::centered_and_justified(egui::Direction::LeftToRight),
                            |ui| atlas.icon(ui, icon, icon_size(ui)),
                        );
                    });
                    row.col(|ui| {
                        ui.add(egui::Label::new(name.to_string_lossy()));
                    });
                    row.col(|ui| {
                        if let Some(size) = size {
                            ui.add(egui::Label::new(format!("{}", ByteSize(size))));
                        }
                    });
                    row.col(|ui| {
                        if let Some(modified) = modified {
                            ui.add(egui::Label::new(format_datetime(modified)));
                        }
                    });

                    let response = row.response();
                    if response.clicked() {
                        self.selected = Some(i_entry);
                        self.file_name = name.clone();
                    }
                    if response.double_clicked() {
                        match kind {
                            FileEntryKind::Parent => {
                                *next_path = self.path.parent().map(|p| p.to_owned());
                            }
                            FileEntryKind::Directory | FileEntryKind::Root => {
                                *next_path = Some(self.path.join(&name));
                            }
                            FileEntryKind::File => {
                                *output = Output::Ok;
                            }
                        }
                    }
                });
            });

        if let Some((index, shift)) = sort_click {
            self.toggle_sort(index, shift);
            self.sort_dirty = true;
            self.visible_dirty = true;
        }
    }

    fn file_name_ui(&mut self, ui: &mut egui::Ui) {
        let mut file_name = self.file_name().to_string_lossy().into_owned();
        let mut file_name_changed = false;

        ui.horizontal(|ui| {
            ui.label(tr!("File name"));

            let current_filter = self.active_filter_idx;
            let mut next_filter = current_filter;
            let filter_width_id = ui.make_persistent_id("filter_width");
            let filter_width = ui
                .data(|d| d.get_temp::<f32>(filter_width_id))
                .unwrap_or(0.0);

            let name_width = (ui.available_width() - filter_width).max(0.0);
            let response = ui.add_sized(
                [name_width, ui.available_height()],
                egui::TextEdit::singleline(&mut file_name),
            );
            file_name_changed = response.changed();
            if self.focus_file_name {
                self.focus_file_name = false;
                response.request_focus();
            }
            let filter_width = if !self.filters.is_empty() {
                let filter_res = egui::ComboBox::from_id_salt("filechooser_filter")
                    .selected_text(self.filters[current_filter].text.as_str())
                    .show_ui(ui, |ui| {
                        for (index, filter) in self.filters.iter().enumerate() {
                            ui.selectable_value(&mut next_filter, index, filter.text.as_str());
                        }
                    })
                    .response;
                filter_res.rect.width()
            } else {
                0.0
            };
            ui.data_mut(|d| d.insert_temp(filter_width_id, filter_width));

            if next_filter != current_filter {
                self.active_filter_idx = next_filter;
                self.visible_dirty = true;
            }
        });
        if file_name_changed {
            self.file_name = OsString::from(file_name);
        }
    }

    fn buttons_ui(&mut self, ui: &mut egui::Ui, output: &mut Output) {
        let font_size = ui.text_style_height(&TextStyle::Body);
        let button_width = 5.5 * font_size;
        let (maybe_next_path, exists) = self.applicable_path();
        let can_ok = exists != ApplicablePathRes::Forbidden;
        let above_modal = ui.memory(|mem| mem.is_above_modal_layer(ui.layer_id()));
        let press_ok = above_modal
            && ui.input_mut(|i| {
                i.consume_shortcut(&egui::KeyboardShortcut::new(
                    egui::Modifiers::NONE,
                    egui::Key::Enter,
                ))
            });
        let press_cancel = above_modal
            && ui.input_mut(|i| {
                i.consume_shortcut(&egui::KeyboardShortcut::new(
                    egui::Modifiers::NONE,
                    egui::Key::Escape,
                ))
            });
        let mut do_ok = press_ok && can_ok;

        ui.horizontal(|ui| {
            if ui
                .add_enabled(
                    can_ok,
                    egui::Button::new(tr!("OK")).min_size(Vec2::new(button_width, 0.0)),
                )
                .clicked()
            {
                do_ok = true;
            }
            if ui
                .add(egui::Button::new(tr!("Cancel")).min_size(Vec2::new(button_width, 0.0)))
                .clicked()
                || press_cancel
            {
                *output = Output::Cancel;
            }
            if self.flags.contains(Flags::SHOW_READ_ONLY) {
                let text = tr!("Read only");
                let height = ui.spacing().interact_size.y;
                ui.allocate_ui_with_layout(
                    Vec2::new(ui.available_width(), height),
                    Layout::right_to_left(Align::Center),
                    |ui| {
                        ui.checkbox(&mut self.read_only, text);
                    },
                );
            }
        });

        if do_ok {
            // Maybe activate something...
            match exists {
                // It is a dir: navigate.
                ApplicablePathRes::Directory => {
                    let _ = self.set_path(maybe_next_path);
                    self.set_file_name("");
                }
                // It is a file: accept.
                ApplicablePathRes::ExistingFile => *output = Output::Ok,
                // New file: accept.
                ApplicablePathRes::NewEntry => *output = Output::Ok,
                // Invalid: ignore.
                ApplicablePathRes::Forbidden => (),
            }
        }
    }

    fn toggle_sort(&mut self, index: usize, shift: bool) {
        if shift {
            if let Some(pos) = self.sort_specs.iter().position(|s| s.index == index) {
                match self.sort_specs[pos].direction {
                    SortDirection::Ascending => {
                        self.sort_specs[pos].direction = SortDirection::Descending;
                    }
                    SortDirection::Descending => {
                        self.sort_specs.remove(pos);
                        if self.sort_specs.is_empty() {
                            self.sort_specs.push(SortSpec {
                                index: 1,
                                direction: SortDirection::Ascending,
                            });
                        }
                    }
                }
            } else {
                self.sort_specs.push(SortSpec {
                    index,
                    direction: SortDirection::Ascending,
                });
            }
        } else if self.sort_specs.len() == 1 && self.sort_specs[0].index == index {
            self.sort_specs[0].direction = match self.sort_specs[0].direction {
                SortDirection::Ascending => SortDirection::Descending,
                SortDirection::Descending => SortDirection::Ascending,
            };
        } else {
            self.sort_specs = vec![SortSpec {
                index,
                direction: SortDirection::Ascending,
            }];
        }
    }

    fn path_pieces(&self) -> Vec<(String, PathBuf)> {
        let mut pieces = Vec::new();
        let mut my_path = PathBuf::new();
        let mut my_disk = None;
        'component: for component in self.path.components() {
            let piece = 'piece: {
                // This is tricky because in normal OSes the root is just '/',
                // but in some weird ones, there are multiple roots
                // ('C:\', 'D:\'). We'll just ignore everything except drive
                // letters.
                match component {
                    Component::Prefix(prefix) => match prefix.kind() {
                        std::path::Prefix::VerbatimDisk(disk) | std::path::Prefix::Disk(disk) => {
                            my_disk = Some(char::from(disk));
                            continue 'component;
                        }
                        _ => (),
                    },
                    Component::RootDir => {
                        if let Some(my_disk) = my_disk.take() {
                            let drive_root =
                                format!("{}:{}", my_disk, component.as_os_str().to_string_lossy());
                            break 'piece Cow::Owned(OsString::from(drive_root));
                        }
                    }
                    _ => (),
                }
                Cow::Borrowed(component.as_os_str())
            };

            my_path.push(&piece);
            pieces.push((piece.to_string_lossy().into_owned(), my_path.clone()));
        }
        pieces
    }

    fn sibling_dirs(&self, my_path: &Path) -> Vec<(PathBuf, bool)> {
        let mut dirs = Vec::new();
        if let Some(parent) = my_path.parent() {
            if let Ok(subdir) = self.dir_enum.read_dir(parent) {
                for d in subdir {
                    if d.kind != FileEntryKind::Directory {
                        continue;
                    }
                    if d.hidden && !self.show_hidden {
                        continue;
                    }

                    let full_d = parent.join(d.name);
                    let sel = full_d == my_path;
                    dirs.push((full_d, sel));
                }
            }
        } else {
            for root in self.dir_enum.roots() {
                let root = PathBuf::from(root.name);
                let sel = root == my_path;
                dirs.push((root, sel));
            }
        }
        dirs.sort_by(|a, b| a.0.cmp(&b.0));
        dirs
    }

    fn applicable_path(&self) -> (PathBuf, ApplicablePathRes) {
        // Path::normalize_lexically would be handy here.
        let mut file_name = self.file_name();

        if file_name.is_empty() {
            (PathBuf::new(), ApplicablePathRes::Forbidden)
        } else if file_name == "." {
            (self.path.to_path_buf(), ApplicablePathRes::Directory)
        } else if file_name == ".." {
            let p = self
                .path
                .parent()
                .map(|p| p.to_path_buf())
                .unwrap_or(self.path.clone());
            (p, ApplicablePathRes::Directory)
        } else {
            let exists = self
                .visible_entries
                .iter()
                .map(|&i| &self.entries[i])
                .find_map(|e| {
                    if e.name == file_name {
                        match e.kind {
                            FileEntryKind::File => {
                                file_name = &e.name;
                                Some(ApplicablePathRes::ExistingFile)
                            }
                            _ => Some(ApplicablePathRes::Directory),
                        }
                    } else {
                        None
                    }
                })
                .or_else(|| {
                    // If there is no entry with the exact name, look for one
                    // without the extension.
                    if Path::new(&file_name).extension().is_some() {
                        return None;
                    }
                    let candidate = self
                        .visible_entries
                        .iter()
                        .map(|&i| &self.entries[i])
                        .find_map(|e| {
                            if e.kind != FileEntryKind::File {
                                return None;
                            }
                            let p = Path::new(&e.name);
                            if p.file_stem() != Some(file_name) {
                                return None;
                            }
                            Some(&e.name)
                        })?;
                    file_name = candidate;
                    Some(ApplicablePathRes::ExistingFile)
                })
                .unwrap_or_else(|| {
                    if self.flags.contains(Flags::MUST_EXIST) {
                        ApplicablePathRes::Forbidden
                    } else {
                        ApplicablePathRes::NewEntry
                    }
                });
            (self.path.join(file_name), exists)
        }
    }

    fn resort_entries(&mut self, specs: &[SortSpec]) {
        let sel = self.selected.map(|i| self.entries[i].name.clone());

        self.entries.sort_by(|a, b| {
            use std::cmp::Ordering;
            // `..` is always the first, no matter the sort order.
            use FileEntryKind::Parent;
            match (a.kind, b.kind) {
                (Parent, Parent) => return Ordering::Equal,
                (Parent, _) => return Ordering::Less,
                (_, Parent) => return Ordering::Greater,
                (_, _) => (),
            }
            for s in specs {
                let res = match s.index {
                    0 => a.kind.cmp(&b.kind),
                    1 => a.name.cmp(&b.name),
                    2 => a.size.cmp(&b.size),
                    3 => a.modified.cmp(&b.modified),
                    _ => continue,
                };
                let res = match s.direction {
                    SortDirection::Ascending => res,
                    SortDirection::Descending => res.reverse(),
                };
                if res.is_ne() {
                    return res;
                }
            }
            Ordering::Equal
        });
        // Restore the selected element.
        self.selected = sel.and_then(|n| self.entries.iter().position(|e| e.name == n));
        // After a sort, recompute the filter because it stores the indices.
        self.visible_dirty = true;
    }

    fn recompute_visible_entries(&mut self) {
        let search_term = self.search_term.to_lowercase();
        self.visible_entries.clear();
        self.visible_entries
            .extend(
                self.entries
                    .iter()
                    .enumerate()
                    .filter_map(|(i_entry, entry)| {
                        if !self.show_hidden && entry.hidden {
                            return None;
                        }
                        // Search term applies to both files and directories.
                        if matches!(entry.kind, FileEntryKind::File | FileEntryKind::Directory)
                            && !search_term.is_empty()
                            && !entry
                                .name
                                .to_string_lossy()
                                .to_lowercase()
                                .contains(&search_term)
                        {
                            return None;
                        }
                        // Filters only apply to regular files.
                        if entry.kind == FileEntryKind::File && !self.filters.is_empty() {
                            let f = &self.filters[self.active_filter_idx];
                            if !f.matches(&entry.name) {
                                return None;
                            }
                        }
                        Some(i_entry)
                    }),
            );
    }
}

/// Extra arguments for the [`FileChooserD::do_ui`] function.
pub struct UiParameters<'a, Preview> {
    atlas: &'a CustomAtlas,
    preview: Preview,
}

/// A trait to build the "preview" section of the UI.
pub trait PreviewBuilder<D: DirEnum = FileSystemDirEnum> {
    /// The width reserved for the preview. Return 0.0 for no preview.
    fn width(&self) -> f32;
    /// Builds the UI for the preview.
    fn do_ui(&mut self, ui: &mut egui::Ui, chooser: &FileChooserD<D>);
}

/// A dummy implementation for [`PreviewBuilder`] that does nothing.
pub struct NoPreview;

impl<D: DirEnum> PreviewBuilder<D> for NoPreview {
    fn width(&self) -> f32 {
        0.0
    }
    fn do_ui(&mut self, _ui: &mut egui::Ui, _chooser: &FileChooserD<D>) {}
}

impl<'a> UiParameters<'a, NoPreview> {
    /// Builds a [`UiParameters`] without preview.
    pub fn new(atlas: &'a CustomAtlas) -> Self {
        UiParameters {
            atlas,
            preview: NoPreview,
        }
    }
    /// Adds a preview object to this [`UiParameters`].
    pub fn with_preview<P: PreviewBuilder<D>, D: DirEnum>(self, preview: P) -> UiParameters<'a, P> {
        UiParameters {
            atlas: self.atlas,
            preview,
        }
    }
}

/// Converts a [`&CustomAtlas`](CustomAtlas) into a [`UiParameters`], with all
/// other values set to their default.
impl<'a> From<&'a CustomAtlas> for UiParameters<'a, NoPreview> {
    fn from(value: &'a CustomAtlas) -> Self {
        UiParameters::new(value)
    }
}

impl FileEntry {
    fn new(rd: &DirEntry) -> FileEntry {
        let name = rd.file_name();
        let (kind, size, modified, hidden);
        if let Ok(meta) = rd.path().metadata() {
            if meta.is_dir() {
                kind = FileEntryKind::Directory;
                size = None;
            } else {
                kind = FileEntryKind::File;
                size = Some(meta.len());
            }
            modified = meta.modified().ok().map(OffsetDateTime::from);
            #[cfg(target_os = "windows")]
            {
                use std::os::windows::fs::MetadataExt;
                hidden = (meta.file_attributes() & 2) != 0; // FILE_ATTRIBUTE_HIDDEN
            }
        } else {
            // Unknown kind, assume a file.
            kind = FileEntryKind::File;
            size = None;
            modified = None;
            #[cfg(target_os = "windows")]
            {
                hidden = false;
            }
        }

        #[cfg(not(target_os = "windows"))]
        {
            hidden = if matches!(kind, FileEntryKind::File | FileEntryKind::Directory) {
                name.as_encoded_bytes().first() == Some(&b'.')
            } else {
                false
            };
        }
        FileEntry {
            name,
            kind,
            size,
            modified,
            hidden,
        }
    }

    fn dot_dot() -> FileEntry {
        FileEntry {
            name: "..".into(),
            kind: FileEntryKind::Parent,
            size: None,
            modified: None,
            hidden: false,
        }
    }
}

macro_rules! image {
    ($name:ident = $file:literal) => {
        fn $name() -> &'static DynamicImage {
            static BYTES: &[u8] = include_bytes!($file);
            static IMG: std::sync::OnceLock<DynamicImage> = std::sync::OnceLock::new();
            IMG.get_or_init(|| {
                image::load_from_memory_with_format(BYTES, image::ImageFormat::Png).unwrap()
            })
        }
    };
}

image! {file_img = "file.png"}
image! {folder_img = "folder.png"}
image! {parent_img = "parent.png"}
image! {hidden_img = "hidden.png"}
image! {mypc_img = "mypc.png"}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum Icon {
    File,
    Folder,
    Parent,
    Hidden,
    MyPc,
}

impl Icon {
    fn fallback_text(self) -> &'static str {
        match self {
            Icon::File => "📄",
            Icon::Folder => "📁",
            Icon::Parent => "⬆",
            Icon::Hidden => "👁",
            Icon::MyPc => "💻",
        }
    }
}

/// Custom atlas for the FileChooser widget.
///
/// In the original crate this was built from an ImGui font atlas. In egui the
/// icons are regular textures, so build it once with
/// [`build_custom_atlas`] and keep it next to your app state.
///
/// The [`Default`] implementation has no textures and makes the widget fall
/// back to text symbols. That is useful for quick tests, but for the intended
/// look build the atlas from the egui context.
#[derive(Clone, Default)]
pub struct CustomAtlas {
    file: Option<egui::TextureHandle>,
    folder: Option<egui::TextureHandle>,
    parent: Option<egui::TextureHandle>,
    hidden: Option<egui::TextureHandle>,
    mypc: Option<egui::TextureHandle>,
}

impl CustomAtlas {
    /// Builds a custom atlas for the given egui context.
    pub fn new(ctx: &egui::Context) -> Self {
        build_custom_atlas(ctx)
    }

    fn texture(&self, icon: Icon) -> Option<&egui::TextureHandle> {
        match icon {
            Icon::File => self.file.as_ref(),
            Icon::Folder => self.folder.as_ref(),
            Icon::Parent => self.parent.as_ref(),
            Icon::Hidden => self.hidden.as_ref(),
            Icon::MyPc => self.mypc.as_ref(),
        }
    }

    fn icon(&self, ui: &mut egui::Ui, icon: Icon, size: f32) {
        match self.texture(icon) {
            Some(texture) => {
                ui.add(egui::Image::from_texture(texture).fit_to_exact_size(Vec2::splat(size)));
            }
            None => {
                ui.label(icon.fallback_text());
            }
        }
    }

    fn icon_button(
        &self,
        ui: &mut egui::Ui,
        icon: Icon,
        selected: bool,
        size: f32,
    ) -> egui::Response {
        match self.texture(icon) {
            Some(texture) => ui.add(
                egui::Button::new(
                    egui::Image::from_texture(texture).fit_to_exact_size(Vec2::splat(size)),
                )
                .selected(selected),
            ),
            None => ui.add(egui::Button::new(icon.fallback_text()).selected(selected)),
        }
    }
}

/// Rebuild the custom atlas.
///
/// Call this on your initialization code and keep the output. You will need it
/// to call [`FileChooserD::do_ui`].
pub fn build_custom_atlas(ctx: &egui::Context) -> CustomAtlas {
    CustomAtlas {
        file: Some(texture_from_image(ctx, "filechooser_file", file_img())),
        folder: Some(texture_from_image(ctx, "filechooser_folder", folder_img())),
        parent: Some(texture_from_image(ctx, "filechooser_parent", parent_img())),
        hidden: Some(texture_from_image(ctx, "filechooser_hidden", hidden_img())),
        mypc: Some(texture_from_image(ctx, "filechooser_mypc", mypc_img())),
    }
}

fn texture_from_image(
    ctx: &egui::Context,
    name: &str,
    image: &'static DynamicImage,
) -> egui::TextureHandle {
    let image = image.to_rgba8();
    let color_image = egui::ColorImage::from_rgba_unmultiplied(
        [image.width() as usize, image.height() as usize],
        image.as_raw(),
    );
    ctx.load_texture(name, color_image, egui::TextureOptions::LINEAR)
}

fn icon_size(ui: &egui::Ui) -> f32 {
    ui.text_style_height(&TextStyle::Body)
}

fn table_row_height(ui: &egui::Ui) -> f32 {
    (ui.spacing().interact_size.y.max(icon_size(ui)) + 2.0 * ui.spacing().button_padding.y)
        .max(18.0)
}

/// The width of an icon-only button such as the "show hidden files" toggle.
fn icon_button_width(ui: &egui::Ui) -> f32 {
    (icon_size(ui) + 2.0 * ui.spacing().button_padding.x).max(ui.spacing().interact_size.y)
}

fn format_datetime(modified: OffsetDateTime) -> String {
    format!(
        "{:04}-{:02}-{:02} {:02}:{:02}:{:02}",
        modified.year(),
        u8::from(modified.month()),
        modified.day(),
        modified.hour(),
        modified.minute(),
        modified.second(),
    )
}
