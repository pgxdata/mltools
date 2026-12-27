use comfy_table::{
    Attribute, Cell, Color, ContentArrangement, Table, presets::UTF8_FULL_CONDENSED,
};
use indicatif::{ProgressBar, ProgressStyle};
use owo_colors::OwoColorize;
use std::io::IsTerminal;
use std::time::Duration;

/// Check whether rich ANSI styling should be enabled on stdout.
pub fn use_color(json: bool, quiet: bool) -> bool {
    if json || quiet {
        return false;
    }
    if std::env::var_os("NO_COLOR").is_some() {
        return false;
    }
    std::io::stdout().is_terminal()
}

pub fn new_spinner(msg: impl Into<String>, enabled: bool) -> ProgressBar {
    if !enabled {
        return ProgressBar::hidden();
    }
    let pb = ProgressBar::new_spinner();
    pb.set_style(
        ProgressStyle::with_template("{spinner:.cyan} {msg} {elapsed:.dim}")
            .unwrap()
            .tick_strings(&["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏", "✓"]),
    );
    pb.set_message(msg.into());
    pb.enable_steady_tick(Duration::from_millis(80));
    pb
}

pub fn print_header(title: &str, color: bool) {
    if color {
        println!("\n{}", title.bold().cyan());
    } else {
        println!("\n{title}");
    }
}

pub fn print_success(msg: &str, color: bool) {
    if color {
        println!("{} {msg}", "✓".green().bold());
    } else {
        println!("[ok] {msg}");
    }
}

pub fn new_table(headers: &[&str], color: bool) -> Table {
    let mut table = Table::new();
    table
        .load_preset(UTF8_FULL_CONDENSED)
        .set_content_arrangement(ContentArrangement::Dynamic);

    let cells: Vec<Cell> = headers
        .iter()
        .map(|h| {
            let mut c = Cell::new(*h);
            if color {
                c = c.add_attribute(Attribute::Bold).fg(Color::Cyan);
            }
            c
        })
        .collect();
    table.set_header(cells);
    table
}
