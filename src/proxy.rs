use anyhow::Result;
use axum::Router;
use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, Method, Request, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::routing::{any, get};
use reqwest::Client;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant, SystemTime};
use tokio::sync::{Mutex, RwLock};

use crate::process::{InstanceStore, RunningInstance};

const INSTANCE_CACHE_TTL: Duration = Duration::from_secs(1);

struct CachedInstances {
    store: InstanceStore,
    live: Vec<RunningInstance>,
    refreshed_at: Instant,
    file_mtime: Option<SystemTime>,
}

#[derive(Clone)]
struct ProxyState {
    client: Client,
    rr_counters: Arc<Mutex<HashMap<String, Arc<AtomicUsize>>>>,
    instance_cache: Arc<RwLock<Option<CachedInstances>>>,
}

impl ProxyState {
    fn new() -> Self {
        Self {
            client: Client::new(),
            rr_counters: Arc::new(Mutex::new(HashMap::new())),
            instance_cache: Arc::new(RwLock::new(None)),
        }
    }

    async fn next_index(&self, key: &str, len: usize) -> usize {
        let mut map = self.rr_counters.lock().await;
        let counter = map
            .entry(key.to_string())
            .or_insert_with(|| Arc::new(AtomicUsize::new(0)))
            .clone();
        counter.fetch_add(1, Ordering::Relaxed) % len
    }

    /// Return cached live instances, reloading from disk only when TTL expires or `instances.json` changes.
    async fn live_snapshot(&self) -> (InstanceStore, Vec<RunningInstance>) {
        let current_mtime = std::fs::metadata(InstanceStore::store_path())
            .and_then(|m| m.modified())
            .ok();

        {
            let guard = self.instance_cache.read().await;
            if let Some(cached) = guard.as_ref()
                && cached.refreshed_at.elapsed() < INSTANCE_CACHE_TTL
                && cached.file_mtime == current_mtime
            {
                return (cached.store.clone(), cached.live.clone());
            }
        }

        let mut store = InstanceStore::load().unwrap_or_default();
        let live = store.refresh_live();
        let mut guard = self.instance_cache.write().await;
        *guard = Some(CachedInstances {
            store: store.clone(),
            live: live.clone(),
            refreshed_at: Instant::now(),
            file_mtime: current_mtime,
        });
        (store, live)
    }
}

/// Start the single-port reverse-proxy / port-forwarding server.
pub async fn run_proxy_server(port: u16) -> Result<()> {
    let state = ProxyState::new();
    let app = Router::new()
        .route("/v1/models", get(list_models_handler))
        .fallback(any(forward_handler))
        .with_state(state);

    let addr = format!("0.0.0.0:{port}");
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    axum::serve(listener, app).await?;
    Ok(())
}

/// Aggregate currently running models for OpenAI-compatible `/v1/models` discovery.
async fn list_models_handler(State(state): State<ProxyState>) -> Response {
    let (_store, live) = state.live_snapshot().await;

    let data: Vec<serde_json::Value> = live
        .iter()
        .map(|inst| {
            serde_json::json!({
                "id": inst.instance_name,
                "object": "model",
                "owned_by": format!("mltools:{}", inst.runtime),
                "model": inst.model_name,
            })
        })
        .collect();

    let body = serde_json::json!({
        "object": "list",
        "data": data,
    });

    (
        StatusCode::OK,
        [("content-type", "application/json")],
        body.to_string(),
    )
        .into_response()
}

/// Transparently forward requests to the matching backend runtime by JSON `model` field (with round-robin).
async fn forward_handler(
    State(state): State<ProxyState>,
    method: Method,
    uri: Uri,
    headers: HeaderMap,
    req: Request<Body>,
) -> Response {
    let body_bytes = match axum::body::to_bytes(req.into_body(), 64 * 1024 * 1024).await {
        Ok(b) => b,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                format!("Failed to read request body: {e}"),
            )
                .into_response();
        }
    };

    let model_name = extract_model_name(&body_bytes);
    let (store, live) = state.live_snapshot().await;

    let target_port = match model_name.as_deref() {
        Some(name) => {
            let matches = store.matching_instances(name);
            if matches.is_empty() {
                return (
                    StatusCode::NOT_FOUND,
                    serde_json::json!({
                        "error": format!("No running instance found for model '{name}'. Run `mltools ps` to see active models.")
                    })
                    .to_string(),
                )
                    .into_response();
            }
            let idx = state.next_index(name, matches.len()).await;
            matches[idx].internal_port
        }
        None => {
            if live.len() == 1 {
                live[0].internal_port
            } else {
                return (
                    StatusCode::BAD_REQUEST,
                    serde_json::json!({
                        "error": "Missing `model` field in request body (multiple or zero instances running)."
                    })
                    .to_string(),
                )
                    .into_response();
            }
        }
    };

    // Routing used the mltools alias; the runtime does not know it.
    let body_bytes = translate_model_name(&state.client, target_port, &body_bytes).await;

    let path_and_query = uri.path_and_query().map(|pq| pq.as_str()).unwrap_or("/");
    let target_url = format!("http://127.0.0.1:{target_port}{path_and_query}");

    let mut upstream_req = state.client.request(method, &target_url);
    for (k, v) in &headers {
        let name = k.as_str();
        if name.eq_ignore_ascii_case("host")
            || name.eq_ignore_ascii_case("content-length")
            || is_hop_by_hop_header(name)
        {
            continue;
        }
        upstream_req = upstream_req.header(k, v);
    }
    if !body_bytes.is_empty() {
        upstream_req = upstream_req.body(body_bytes);
    }

    match upstream_req.send().await {
        Ok(upstream_resp) => {
            let status = upstream_resp.status();
            let resp_headers = upstream_resp.headers().clone();
            let stream = upstream_resp.bytes_stream();
            let mut builder = Response::builder().status(status);
            for (k, v) in &resp_headers {
                if is_hop_by_hop_header(k.as_str()) {
                    continue;
                }
                builder = builder.header(k, v);
            }
            builder
                .body(Body::from_stream(stream))
                .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
        }
        Err(e) => (
            StatusCode::BAD_GATEWAY,
            serde_json::json!({ "error": format!("Upstream runtime error: {e}") }).to_string(),
        )
            .into_response(),
    }
}

/// Rewrite a request body so the target runtime sees the name it serves under.
///
/// Routing happens on the mltools alias, but the runtime does not know that alias:
/// mlx-lm looks an unrecognised `model` field up as a Hugging Face repo id and answers
/// 404. Everything the runtime is happy with passes through byte-for-byte — bodies
/// without a string `model` field, non-JSON bodies, runtimes that report the name the
/// caller already sent, and backends that do not answer `/v1/models` at all.
async fn translate_model_name(client: &Client, target_port: u16, body: &[u8]) -> Vec<u8> {
    let Some(requested) = extract_model_name(body) else {
        return body.to_vec();
    };
    let Some(served) = crate::chat::discover_served_model(client, target_port).await else {
        return body.to_vec();
    };
    if served == requested {
        return body.to_vec();
    }
    with_model_field(body, &served).unwrap_or_else(|| body.to_vec())
}

/// Return `body` with its JSON `model` field replaced, or `None` when the body is not a
/// JSON object carrying a string `model`.
fn with_model_field(body: &[u8], model: &str) -> Option<Vec<u8>> {
    let mut value: serde_json::Value = serde_json::from_slice(body).ok()?;
    let obj = value.as_object_mut()?;
    if !obj.get("model")?.is_string() {
        return None;
    }
    obj.insert(
        "model".to_string(),
        serde_json::Value::String(model.to_string()),
    );
    serde_json::to_vec(&value).ok()
}

fn is_hop_by_hop_header(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "connection"
            | "keep-alive"
            | "proxy-authenticate"
            | "proxy-authorization"
            | "te"
            | "trailers"
            | "transfer-encoding"
            | "upgrade"
    )
}

pub fn extract_model_name(body: &[u8]) -> Option<String> {
    if body.is_empty() {
        return None;
    }
    let v: serde_json::Value = serde_json::from_slice(body).ok()?;
    v.get("model")?.as_str().map(|s| s.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extract_model_name() {
        let body = br#"{"model": "qwen7b", "messages": []}"#;
        assert_eq!(extract_model_name(body).as_deref(), Some("qwen7b"));
        assert_eq!(extract_model_name(b"{}"), None);
    }

    /// Rewriting must not disturb anything else in the body: streaming, sampling
    /// parameters and multimodal content all ride along untouched.
    #[test]
    fn test_with_model_field_preserves_the_rest_of_the_body() {
        let body = br#"{"model":"gemma-4-e2b-it","messages":[{"role":"user","content":"Hi"}],"stream":true,"temperature":0.7}"#;
        let rewritten: serde_json::Value =
            serde_json::from_slice(&with_model_field(body, "/models/gemma").unwrap()).unwrap();

        assert_eq!(rewritten["model"], "/models/gemma");
        assert_eq!(rewritten["stream"], true);
        assert_eq!(rewritten["temperature"], 0.7);
        assert_eq!(rewritten["messages"][0]["content"], "Hi");
    }

    /// A body the proxy cannot safely edit is forwarded as-is rather than mangled.
    #[test]
    fn test_with_model_field_leaves_uneditbable_bodies_alone() {
        assert_eq!(with_model_field(b"{}", "/m"), None);
        assert_eq!(with_model_field(b"", "/m"), None);
        assert_eq!(with_model_field(b"not json", "/m"), None);
        assert_eq!(with_model_field(br#"{"model": 7}"#, "/m"), None);
        // A non-object JSON body has no `model` field to replace.
        assert_eq!(with_model_field(b"[1,2,3]", "/m"), None);
    }

    #[tokio::test]
    async fn test_round_robin_counter() {
        let state = ProxyState::new();
        assert_eq!(state.next_index("qwen7b", 3).await, 0);
        assert_eq!(state.next_index("qwen7b", 3).await, 1);
        assert_eq!(state.next_index("qwen7b", 3).await, 2);
        assert_eq!(state.next_index("qwen7b", 3).await, 0);
    }
}
