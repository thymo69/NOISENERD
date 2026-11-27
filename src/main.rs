#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod gui;

fn main() -> anyhow::Result<()> {
    // A file path argument opens that file (also works with "Open with").
    gui::run(std::env::args_os().nth(1).map(std::path::PathBuf::from))
}
