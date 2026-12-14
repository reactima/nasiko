//! Optional OpenFGA Policy Enforcement Point (PEP) and caller identity header resolver.
//!
//! When `OPENFGA_API_URL` and `OPENFGA_STORE_ID` are set, Nasiko delegates per-agent
//! `can_invoke` authorization checks (`Check` and `ListObjects`) to OpenFGA as the single
//! source of truth, emitting canonical `audit = true` structured logs on every decision.
//! When unset, all functions return `None` and Nasiko falls back to its native `agent_grants`
//! rules with zero behavioral change.
//!
//! Environment variables:
//! - `OPENFGA_API_URL`: Base URL of OpenFGA (e.g. `https://openfpa.zeroread.com`)
//! - `OPENFGA_STORE_ID`: OpenFGA store ID
//! - `OPENFGA_API_TOKEN`: Optional Bearer token (`OPENFGA_AUTHN_METHOD=preshared`)
//! - `OPENFGA_MODEL_ID`: Optional pinned authorization model ID
//! - `OPENFGA_FAIL_OPEN`: `true` to allow on OpenFGA network errors (default: `false`)
//! - `OPENFGA_DEFAULT_ORG_ID` / `OIDC_ORG_ID`: Optional org ID propagated via `x-org-id`

use std::collections::HashSet;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use dashmap::DashMap;
use serde::{Deserialize, Serialize};
use sqlx::PgPool;
use uuid::Uuid;

use crate::auth::Claims;

const EMAIL_CACHE_TTL: Duration = Duration::from_secs(60);
const OPENFGA_TIMEOUT: Duration = Duration::from_secs(3);

#[derive(Clone, Debug)]
pub struct OpenFgaConfig {
    pub api_url: String,
    pub store_id: String,
    pub api_token: Option<String>,
    pub model_id: Option<String>,
    pub fail_open: bool,
}

impl OpenFgaConfig {
    pub fn from_env() -> Option<Self> {
        let api_url = std::env::var("OPENFGA_API_URL")
            .ok()
            .map(|s| s.trim().trim_end_matches('/').to_owned())
            .filter(|s| !s.is_empty())?;
        let store_id = std::env::var("OPENFGA_STORE_ID")
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())?;
        let api_token = std::env::var("OPENFGA_API_TOKEN")
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty());
        let model_id = std::env::var("OPENFGA_MODEL_ID")
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty());
        let fail_open = std::env::var("OPENFGA_FAIL_OPEN")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"));
        Some(Self {
            api_url,
            store_id,
            api_token,
            model_id,
            fail_open,
        })
    }
}

fn http_client() -> &'static reqwest::Client {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .timeout(OPENFGA_TIMEOUT)
            .build()
            .expect("build openfga reqwest client")
    })
}

fn email_cache() -> &'static DashMap<Uuid, (Option<String>, Instant)> {
    static CACHE: OnceLock<DashMap<Uuid, (Option<String>, Instant)>> = OnceLock::new();
    CACHE.get_or_init(DashMap::new)
}

/// True when `OPENFGA_API_URL` and `OPENFGA_STORE_ID` are both configured.
pub fn is_enabled() -> bool {
    OpenFgaConfig::from_env().is_some()
}

/// Default org ID from environment (`OPENFGA_DEFAULT_ORG_ID` or `OIDC_ORG_ID`), if configured.
pub fn default_org_id() -> Option<String> {
    std::env::var("OPENFGA_DEFAULT_ORG_ID")
        .ok()
        .or_else(|| std::env::var("OIDC_ORG_ID").ok())
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
}

/// Resolve the caller's `(email, org_id)` for downstream `x-user-email` and `x-org-id`
/// identity propagation headers. Uses a 60-second in-memory cache per user UUID.
pub async fn resolve_caller_headers(
    db: &PgPool,
    user_id: Uuid,
    username_fallback: &str,
) -> (Option<String>, Option<String>) {
    let email = resolve_user_email(db, user_id, username_fallback).await;
    (email, default_org_id())
}

async fn resolve_user_email(db: &PgPool, user_id: Uuid, username_fallback: &str) -> Option<String> {
    if let Some(entry) = email_cache().get(&user_id)
        && entry.1.elapsed() < EMAIL_CACHE_TTL
    {
        return entry.0.clone();
    }

    let db_email = sqlx::query_scalar::<_, Option<String>>(
        "SELECT email FROM users WHERE id = $1",
    )
    .bind(user_id)
    .fetch_optional(db)
    .await
    .ok()
    .flatten()
    .flatten()
    .map(|s| s.trim().to_ascii_lowercase())
    .filter(|s| !s.is_empty());

    let resolved = db_email.or_else(|| {
        let u = username_fallback.trim().to_ascii_lowercase();
        if u.contains('@') { Some(u) } else { None }
    });

    email_cache().insert(user_id, (resolved.clone(), Instant::now()));
    resolved
}

#[derive(Serialize)]
struct CheckRequest<'a> {
    tuple_key: TupleKey<'a>,
    #[serde(skip_serializing_if = "Option::is_none")]
    authorization_model_id: Option<&'a str>,
}

#[derive(Serialize)]
struct TupleKey<'a> {
    user: &'a str,
    relation: &'a str,
    object: &'a str,
}

#[derive(Deserialize)]
struct CheckResponse {
    #[serde(default)]
    allowed: bool,
}

#[derive(Serialize)]
struct ListObjectsRequest<'a> {
    user: &'a str,
    relation: &'a str,
    #[serde(rename = "type")]
    object_type: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    authorization_model_id: Option<&'a str>,
}

#[derive(Deserialize)]
struct ListObjectsResponse {
    #[serde(default)]
    objects: Vec<String>,
}

/// Call OpenFGA `POST /stores/{store_id}/check` for `(user, relation, object)`.
pub async fn check_tuple(
    cfg: &OpenFgaConfig,
    user: &str,
    relation: &str,
    object: &str,
) -> Result<bool, String> {
    let url = format!("{}/stores/{}/check", cfg.api_url, cfg.store_id);
    let body = CheckRequest {
        tuple_key: TupleKey {
            user,
            relation,
            object,
        },
        authorization_model_id: cfg.model_id.as_deref(),
    };
    let mut req = http_client().post(&url).json(&body);
    if let Some(tok) = cfg.api_token.as_deref() {
        req = req.bearer_auth(tok);
    }
    let resp = req
        .send()
        .await
        .map_err(|e| format!("openfga check transport error: {e}"))?;
    if !resp.status().is_success() {
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        return Err(format!("openfga check HTTP {status}: {text}"));
    }
    let parsed: CheckResponse = resp
        .json()
        .await
        .map_err(|e| format!("openfga check decode error: {e}"))?;
    Ok(parsed.allowed)
}

/// Call OpenFGA `POST /stores/{store_id}/list-objects` and return stripped agent names.
pub async fn list_objects(
    cfg: &OpenFgaConfig,
    user: &str,
    relation: &str,
    object_type: &str,
) -> Result<HashSet<String>, String> {
    let url = format!("{}/stores/{}/list-objects", cfg.api_url, cfg.store_id);
    let body = ListObjectsRequest {
        user,
        relation,
        object_type,
        authorization_model_id: cfg.model_id.as_deref(),
    };
    let mut req = http_client().post(&url).json(&body);
    if let Some(tok) = cfg.api_token.as_deref() {
        req = req.bearer_auth(tok);
    }
    let resp = req
        .send()
        .await
        .map_err(|e| format!("openfga list-objects transport error: {e}"))?;
    if !resp.status().is_success() {
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        return Err(format!("openfga list-objects HTTP {status}: {text}"));
    }
    let parsed: ListObjectsResponse = resp
        .json()
        .await
        .map_err(|e| format!("openfga list-objects decode error: {e}"))?;
    let prefix = format!("{object_type}:");
    Ok(parsed
        .objects
        .into_iter()
        .filter_map(|o| o.strip_prefix(&prefix).map(str::to_owned))
        .collect())
}

/// Check if `claims` may invoke `agent_id` according to OpenFGA.
///
/// Returns `None` when OpenFGA is not configured so callers fall back to native `agent_grants`.
pub async fn check_agent_access(db: &PgPool, claims: &Claims, agent_id: Uuid) -> Option<bool> {
    let cfg = OpenFgaConfig::from_env()?;
    if claims.is_superuser {
        return Some(true);
    }
    let Ok(user_uuid) = claims.user_uuid() else {
        return Some(false);
    };

    let row = sqlx::query_as::<_, (String, Uuid)>(
        "SELECT name, owner_id FROM agents WHERE id = $1 AND deleted_at IS NULL",
    )
    .bind(agent_id)
    .fetch_optional(db)
    .await
    .ok()?;
    let Some((agent_name, owner_id)) = row else {
        return Some(false);
    };
    if owner_id == user_uuid {
        return Some(true);
    }

    let actor_email = resolve_user_email(db, user_uuid, &claims.username)
        .await
        .unwrap_or_else(|| claims.username.trim().to_ascii_lowercase());
    let fga_user = format!("user:{actor_email}");
    let fga_object = format!("agent:{agent_name}");
    let org_id = default_org_id().unwrap_or_default();

    let allowed = match check_tuple(&cfg, &fga_user, "can_invoke", &fga_object).await {
        Ok(val) => val,
        Err(err) => {
            tracing::warn!(
                audit = true,
                service = "nasiko",
                event = "openfga_check_error",
                actor_email = %actor_email,
                actor_sub = %claims.sub,
                org_id = %org_id,
                action = "agent.invoke",
                target = %fga_object,
                decision = if cfg.fail_open { "ALLOW" } else { "DENY" },
                error = %err,
                "openfga agent check failed"
            );
            return Some(cfg.fail_open);
        }
    };

    if allowed {
        tracing::info!(
            audit = true,
            service = "nasiko",
            event = "openfga_agent_check",
            actor_email = %actor_email,
            actor_sub = %claims.sub,
            org_id = %org_id,
            action = "agent.invoke",
            target = %fga_object,
            decision = "ALLOW",
            "openfga agent invoke allowed"
        );
    } else {
        tracing::warn!(
            audit = true,
            service = "nasiko",
            event = "openfga_agent_check",
            actor_email = %actor_email,
            actor_sub = %claims.sub,
            org_id = %org_id,
            action = "agent.invoke",
            target = %fga_object,
            decision = "DENY",
            reason = "openfga_denied",
            "openfga agent invoke denied"
        );
    }
    Some(allowed)
}

/// Return the set of agent names `claims` can invoke according to OpenFGA `ListObjects`.
///
/// Returns `None` when OpenFGA is not configured.
pub async fn list_invokable_agent_names(db: &PgPool, claims: &Claims) -> Option<HashSet<String>> {
    let cfg = OpenFgaConfig::from_env()?;
    let Ok(user_uuid) = claims.user_uuid() else {
        return Some(HashSet::new());
    };
    let actor_email = resolve_user_email(db, user_uuid, &claims.username)
        .await
        .unwrap_or_else(|| claims.username.trim().to_ascii_lowercase());
    let fga_user = format!("user:{actor_email}");

    match list_objects(&cfg, &fga_user, "can_invoke", "agent").await {
        Ok(names) => Some(names),
        Err(err) => {
            tracing::warn!(
                audit = true,
                service = "nasiko",
                event = "openfga_list_objects_error",
                actor_email = %actor_email,
                error = %err,
                "openfga list-objects failed"
            );
            Some(HashSet::new())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{Json, Router, extract::State, http::HeaderMap, routing::post};
    use serde_json::{Value, json};
    use tokio::net::TcpListener;

    async fn start_mock_openfga(
        expected_token: &'static str,
        allowed: bool,
        objects: Vec<&'static str>,
    ) -> String {
        #[derive(Clone)]
        struct MockState {
            token: &'static str,
            allowed: bool,
            objects: Vec<&'static str>,
        }

        async fn handle_check(
            State(st): State<MockState>,
            headers: HeaderMap,
            Json(body): Json<Value>,
        ) -> (axum::http::StatusCode, Json<Value>) {
            let auth = headers
                .get(axum::http::header::AUTHORIZATION)
                .and_then(|v| v.to_str().ok())
                .unwrap_or("");
            if auth != format!("Bearer {}", st.token) {
                return (
                    axum::http::StatusCode::UNAUTHORIZED,
                    Json(json!({"code": "unauthenticated"})),
                );
            }
            assert_eq!(body["tuple_key"]["relation"], "can_invoke");
            (axum::http::StatusCode::OK, Json(json!({"allowed": st.allowed})))
        }

        async fn handle_list_objects(
            State(st): State<MockState>,
            headers: HeaderMap,
            Json(body): Json<Value>,
        ) -> (axum::http::StatusCode, Json<Value>) {
            let auth = headers
                .get(axum::http::header::AUTHORIZATION)
                .and_then(|v| v.to_str().ok())
                .unwrap_or("");
            if auth != format!("Bearer {}", st.token) {
                return (
                    axum::http::StatusCode::UNAUTHORIZED,
                    Json(json!({"code": "unauthenticated"})),
                );
            }
            assert_eq!(body["type"], "agent");
            (axum::http::StatusCode::OK, Json(json!({"objects": st.objects})))
        }

        let app = Router::new()
            .route("/stores/{store_id}/check", post(handle_check))
            .route("/stores/{store_id}/list-objects", post(handle_list_objects))
            .with_state(MockState {
                token: expected_token,
                allowed,
                objects,
            });
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        format!("http://{addr}")
    }

    #[tokio::test]
    async fn check_tuple_honors_allow_deny_and_bearer_token() {
        let url = start_mock_openfga("secret-tok", true, vec!["agent:tchk-rag-lab"]).await;
        let cfg = OpenFgaConfig {
            api_url: url.clone(),
            store_id: "01TESTSTORE".into(),
            api_token: Some("secret-tok".into()),
            model_id: None,
            fail_open: false,
        };
        assert!(
            check_tuple(&cfg, "user:user1@tchk.local", "can_invoke", "agent:tchk-rag-lab")
                .await
                .unwrap()
        );

        let bad_cfg = OpenFgaConfig {
            api_token: Some("wrong-tok".into()),
            ..cfg.clone()
        };
        assert!(
            check_tuple(&bad_cfg, "user:user1@tchk.local", "can_invoke", "agent:tchk-rag-lab")
                .await
                .is_err()
        );

        let deny_url = start_mock_openfga("secret-tok", false, vec![]).await;
        let deny_cfg = OpenFgaConfig {
            api_url: deny_url,
            ..cfg
        };
        assert!(
            !check_tuple(&deny_cfg, "user:user1@tchk.local", "can_invoke", "agent:job-searcher")
                .await
                .unwrap()
        );
    }

    #[tokio::test]
    async fn list_objects_strips_agent_prefix() {
        let url = start_mock_openfga(
            "secret-tok",
            true,
            vec!["agent:tchk-rag-lab", "agent:deep-research-agent"],
        )
        .await;
        let cfg = OpenFgaConfig {
            api_url: url,
            store_id: "01TESTSTORE".into(),
            api_token: Some("secret-tok".into()),
            model_id: None,
            fail_open: false,
        };
        let names = list_objects(&cfg, "user:user1@tchk.local", "can_invoke", "agent")
            .await
            .unwrap();
        assert_eq!(names.len(), 2);
        assert!(names.contains("tchk-rag-lab"));
        assert!(names.contains("deep-research-agent"));
    }
}
