use comfy_table::{
    Attribute, Cell, Color, ContentArrangement, Table, presets::UTF8_FULL_CONDENSED,
};
use indicatif::{ProgressBar, ProgressDrawTarget, ProgressStyle};
use owo_colors::OwoColorize;
use std::io::IsTerminal;
use std::path::Path;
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

/// Check whether live timeline UI should be enabled on stderr.
pub fn use_live_ui(json: bool, quiet: bool) -> bool {
    if json || quiet {
        return false;
    }
    if std::env::var_os("NO_COLOR").is_some() {
        return false;
    }
    std::io::stderr().is_terminal()
}

pub fn new_spinner(msg: impl Into<String>, enabled: bool) -> ProgressBar {
    if !enabled {
        return ProgressBar::hidden();
    }
    let pb = ProgressBar::new_spinner();
    pb.set_draw_target(ProgressDrawTarget::stderr());
    pb.set_style(
        ProgressStyle::with_template("{spinner:.cyan} {msg} {elapsed:.dim}")
            .unwrap()
            .tick_strings(&["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏", "✓"]),
    );
    pb.set_message(msg.into());
    pb.enable_steady_tick(Duration::from_millis(80));
    pb
}

/// Timeline-indented live spinner rendered on stderr (`│  ⠋ Label   detail  1.2s`).
pub fn new_timeline_spinner(label: &str, detail: impl Into<String>, enabled: bool) -> ProgressBar {
    if !enabled {
        return ProgressBar::hidden();
    }
    let pb = ProgressBar::new_spinner();
    pb.set_draw_target(ProgressDrawTarget::stderr());
    let tpl = format!("│  {{spinner:.cyan}} {:<9} {{msg}} {{elapsed:.dim}}", label);
    pb.set_style(
        ProgressStyle::with_template(&tpl)
            .unwrap()
            .tick_strings(&["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏", "✓"]),
    );
    pb.set_message(detail.into());
    pb.enable_steady_tick(Duration::from_millis(80));
    pb
}

pub fn print_run_banner(target: &str, color: bool) {
    if color {
        eprintln!(
            "{} {} {}",
            "╭─".dimmed(),
            "mltools run".bold().cyan(),
            format!("· {target}").dimmed()
        );
        eprintln!("{}", "│".dimmed());
    } else {
        eprintln!("-- mltools run: {target}");
    }
}

pub fn print_step_done(label: &str, detail: &str, elapsed: Duration, color: bool) {
    let secs = format!("{:.1}s", elapsed.as_secs_f64());
    if color {
        eprintln!(
            "{}  {} {:<9} {}  {}",
            "│".dimmed(),
            "✓".green().bold(),
            label.bold(),
            detail,
            secs.dimmed()
        );
    } else {
        eprintln!("  [ok] {label:<9} {detail} ({secs})");
    }
}

pub fn print_step_fail(label: &str, detail: &str, color: bool) {
    if color {
        eprintln!(
            "{}  {} {:<9} {}",
            "│".dimmed(),
            "✗".red().bold(),
            label.red().bold(),
            detail.red()
        );
    } else {
        eprintln!("  [err] {label:<9} {detail}");
    }
}

pub fn print_timeline_end(color: bool) {
    if color {
        eprintln!(
            "{}\n",
            "╰────────────────────────────────────────────────────────────────────".dimmed()
        );
    } else {
        eprintln!();
    }
}

/// Read the last non-empty line of a log file (truncated for single-line spinner preview).
pub fn tail_last_line(path: &Path, max_chars: usize) -> Option<String> {
    let content = std::fs::read_to_string(path).ok()?;
    let line = content
        .lines()
        .rev()
        .map(str::trim)
        .find(|l| !l.is_empty())?;
    let truncated: String = line.chars().take(max_chars).collect();
    Some(truncated)
}

/// Read the last N lines of a log file for error diagnostics.
pub fn tail_lines(path: &Path, n: usize) -> Vec<String> {
    let Ok(content) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    let all: Vec<&str> = content.lines().collect();
    let start = all.len().saturating_sub(n);
    all[start..].iter().map(|s| (*s).to_string()).collect()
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
