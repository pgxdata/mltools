use anyhow::{Result, bail};
use futures_util::StreamExt;
use owo_colors::OwoColorize;
use reqwest::Client;
use serde_json::{Value, json};
use std::io::{self, Write};
use std::time::Instant;

use crate::ui;

/// Extract text delta from a single OpenAI-compatible SSE `data: {...}` line.
pub fn parse_sse_delta(line: &str) -> Option<String> {
    let trimmed = line.trim();
    let data = trimmed.strip_prefix("data:")?.trim();
    if data == "[DONE]" || data.is_empty() {
        return None;
    }
    let v: Value = serde_json::from_str(data).ok()?;
    v.pointer("/choices/0/delta/content")
        .and_then(|c| c.as_str())
        .map(|s| s.to_string())
}

/// Stream a chat completion turn to stdout (with Thinking spinner + TTFT/tok/s on stderr).
pub async fn stream_chat_turn(
    client: &Client,
    port: u16,
    model_name: &str,
    messages: &[Value],
    color: bool,
    json_mode: bool,
) -> Result<String> {
    let url = format!("http://127.0.0.1:{port}/v1/chat/completions");
    let payload = json!({
        "model": model_name,
        "messages": messages,
        "stream": !json_mode,
    });

    let start = Instant::now();
    let thinking_sp =
        ui::new_timeline_spinner("Thinking", "Generating response...", color && !json_mode);

    let resp = client.post(&url).json(&payload).send().await?;
    if !resp.status().is_success() {
        thinking_sp.finish_and_clear();
        bail!("Runtime returned HTTP {} for chat request", resp.status());
    }

    if json_mode {
        let body: Value = resp.json().await?;
        println!("{}", serde_json::to_string_pretty(&body)?);
        let text = body
            .pointer("/choices/0/message/content")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        return Ok(text);
    }

    let mut full_reply = String::new();
    let mut chunks_count: usize = 0;
    let mut ttft: Option<f64> = None;
    let mut byte_buf: Vec<u8> = Vec::new();
    let mut stream = resp.bytes_stream();
    let mut stdout = io::stdout();

    let mut handle_line = |line: &str| {
        if let Some(delta) = parse_sse_delta(line) {
            if ttft.is_none() {
                ttft = Some(start.elapsed().as_secs_f64());
                thinking_sp.finish_and_clear();
            }
            print!("{delta}");
            let _ = stdout.flush();
            full_reply.push_str(&delta);
            chunks_count += 1;
        }
    };

    while let Some(chunk) = stream.next().await {
        let bytes = chunk?;
        byte_buf.extend_from_slice(&bytes);
        while let Some(pos) = byte_buf.iter().position(|&b| b == b'\n') {
            let line_bytes: Vec<u8> = byte_buf.drain(..=pos).collect();
            let line = String::from_utf8_lossy(&line_bytes);
            handle_line(&line);
        }
    }
    if !byte_buf.is_empty() {
        let line = String::from_utf8_lossy(&byte_buf);
        handle_line(&line);
    }
    if ttft.is_none() {
        thinking_sp.finish_and_clear();
    }
    println!();

    let elapsed = start.elapsed().as_secs_f64().max(0.001);
    let tps = (chunks_count as f64) / elapsed;
    let ttft_str = ttft.map(|t| format!(" · TTFT {t:.2}s")).unwrap_or_default();
    if color {
        eprintln!(
            "\n{}",
            format!("[{chunks_count} tokens{ttft_str} · {tps:.1} tok/s · {elapsed:.2}s]").dimmed()
        );
    }

    Ok(full_reply)
}

/// Interactive REPL chat session (`mltools run <model>` without `-d` or prompt).
pub async fn run_interactive_chat(
    client: &Client,
    port: u16,
    model_name: &str,
    color: bool,
) -> Result<()> {
    use tokio::io::AsyncBufReadExt;

    if color {
        eprintln!(
            "{}",
            format!("Interactive chat with '{model_name}' (type `/exit` or Ctrl+D to quit)")
                .cyan()
                .bold()
        );
    } else {
        eprintln!("Interactive chat with '{model_name}' (type `/exit` or Ctrl+D to quit)");
    }

    let mut messages: Vec<Value> = Vec::new();
    let mut stdin_reader = tokio::io::BufReader::new(tokio::io::stdin());
    let mut stdout = io::stdout();

    loop {
        if color {
            print!("{} ", ">>>".green().bold());
        } else {
            print!(">>> ");
        }
        stdout.flush()?;

        let mut line = String::new();
        let n = stdin_reader.read_line(&mut line).await?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if matches!(trimmed, "/exit" | "/quit" | "/bye") {
            break;
        }

        messages.push(json!({"role": "user", "content": trimmed}));
        let reply = stream_chat_turn(client, port, model_name, &messages, color, false).await?;
        messages.push(json!({"role": "assistant", "content": reply}));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_sse_delta() {
        let line = r#"data: {"choices":[{"delta":{"content":"Hello"}}]}"#;
        assert_eq!(parse_sse_delta(line).as_deref(), Some("Hello"));
        assert_eq!(parse_sse_delta("data: [DONE]"), None);
        assert_eq!(parse_sse_delta(""), None);
    }
}
