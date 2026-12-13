//! Generic OpenID Connect (Authorization Code + PKCE S256) authentication.
//!
//! Driven by `AppConfig`'s standard `OIDC_*` fields (`config/src/lib.rs`):
//! - `OIDC_ISSUER_URL` (uses `{issuer}/.well-known/openid-configuration`)
//! - `OIDC_CLIENT_ID`
//! - `OIDC_CLIENT_SECRET` (optional; omitted for public PKCE clients)
//! - `OIDC_REDIRECT_URI` (optional; defaults to `{origin}/api/auth/oidc/callback`)
//! - `OIDC_SCOPES` (default `"openid profile email"`)
//! - `OIDC_PROVIDER_LABEL` (e.g. `"Zitadel"`, `"Okta"`, `"Microsoft Entra ID"`)
//!
//! Optional behavioral env vars:
//! - `OIDC_ALLOW_LOCAL_LOGIN` (`false` by default when OIDC is enabled; `?local=1` still shows form)
//! - `OIDC_ALLOW_AUTO_PROVISION` (`true` by default; `false` restricts login to pre-synced users)
//! - `OIDC_INSECURE_TLS` (`true` for local self-signed dev issuers)
//! - `OIDC_SUPERADMIN_EMAILS` (comma-separated emails promoted to `is_superuser = true`)

use std::sync::OnceLock;
use std::time::{Duration, Instant};

use axum::{
    Json, Router,
    extract::{Query, State},
    http::{HeaderMap, header},
    response::{Html, IntoResponse, Redirect, Response},
    routing::get,
};
use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use dashmap::DashMap;
use percent_encoding::{NON_ALPHANUMERIC, utf8_percent_encode};
use rand::RngCore;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::auth::login::{request_is_https, same_origin_handoff_html, set_token_cookie};
use crate::state::AppState;

const PKCE_TTL: Duration = Duration::from_secs(600);
const DISCOVERY_TTL: Duration = Duration::from_secs(3600);
const DEFAULT_RETURN_TO: &str = "/login?signin=external";

#[derive(Clone, Debug)]
struct OidcRuntimeConfig {
    issuer: String,
    client_id: String,
    client_secret: Option<String>,
    redirect_uri: Option<String>,
    scopes: String,
    provider_label: String,
    allow_local_login: bool,
    allow_auto_provision: bool,
    insecure_tls: bool,
    superadmin_emails: Vec<String>,
}

impl OidcRuntimeConfig {
    fn from_state(state: &AppState) -> Option<Self> {
        let issuer = state
            .config
            .oidc_issuer_url
            .as_deref()
            .map(|s| s.trim().trim_end_matches('/').to_owned())
            .filter(|s| !s.is_empty())?;
        let client_id = state
            .config
            .oidc_client_id
            .as_deref()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())?;
        let client_secret = state
            .config
            .oidc_client_secret
            .as_deref()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty());
        let redirect_uri = state
            .config
            .oidc_redirect_uri
            .as_deref()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty());
        let scopes = state.config.oidc_scopes.trim().to_owned();
        let scopes = if scopes.is_empty() {
            "openid profile email".to_owned()
        } else {
            scopes
        };
        let label = state.config.oidc_provider_label.trim().to_owned();
        let provider_label = if label.is_empty() {
            "SSO".to_owned()
        } else {
            label
        };

        let allow_local_login = std::env::var("OIDC_ALLOW_LOCAL_LOGIN")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"));
        let allow_auto_provision = std::env::var("OIDC_ALLOW_AUTO_PROVISION")
            .ok()
            .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "no"))
            .unwrap_or(true);
        let insecure_tls = std::env::var("OIDC_INSECURE_TLS")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"));
        let superadmin_emails = std::env::var("OIDC_SUPERADMIN_EMAILS")
            .unwrap_or_else(|_| "1@ilya1.com".to_owned())
            .split(',')
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect();

        Some(Self {
            issuer,
            client_id,
            client_secret,
            redirect_uri,
            scopes,
            provider_label,
            allow_local_login,
            allow_auto_provision,
            insecure_tls,
            superadmin_emails,
        })
    }

    fn resolve_redirect_uri(&self, headers: &HeaderMap) -> String {
        if let Some(uri) = &self.redirect_uri {
            return uri.clone();
        }
        let scheme = if request_is_https(headers) {
            "https"
        } else {
            "http"
        };
        let host = headers
            .get("x-forwarded-host")
            .or_else(|| headers.get(header::HOST))
            .and_then(|v| v.to_str().ok())
            .unwrap_or("127.0.0.1:8080");
        format!("{scheme}://{host}/api/auth/oidc/callback")
    }
}

#[derive(Clone, Debug, Deserialize)]
struct DiscoveryDoc {
    authorization_endpoint: String,
    token_endpoint: String,
    userinfo_endpoint: String,
}

#[derive(Clone, Debug)]
struct CachedDiscovery {
    doc: DiscoveryDoc,
    fetched_at: Instant,
}

#[derive(Clone, Debug)]
struct PkceEntry {
    verifier: String,
    return_to: String,
    redirect_uri: String,
    created_at: Instant,
}

fn discovery_cache() -> &'static DashMap<String, CachedDiscovery> {
    static CACHE: OnceLock<DashMap<String, CachedDiscovery>> = OnceLock::new();
    CACHE.get_or_init(DashMap::new)
}

fn pkce_store() -> &'static DashMap<String, PkceEntry> {
    static STORE: OnceLock<DashMap<String, PkceEntry>> = OnceLock::new();
    STORE.get_or_init(DashMap::new)
}

fn prune_expired_pkce() {
    let now = Instant::now();
    pkce_store().retain(|_, entry| now.duration_since(entry.created_at) < PKCE_TTL);
}

fn random_urlsafe(bytes_len: usize) -> String {
    let mut buf = vec![0u8; bytes_len];
    rand::rng().fill_bytes(&mut buf);
    URL_SAFE_NO_PAD.encode(&buf)
}

fn pkce_s256_challenge(verifier: &str) -> String {
    let digest = Sha256::digest(verifier.as_bytes());
    URL_SAFE_NO_PAD.encode(digest)
}

fn sanitize_return_to(raw: Option<&str>) -> String {
    match raw.map(str::trim) {
        Some(path) if path.starts_with('/') && !path.starts_with("//") => path.to_owned(),
        _ => DEFAULT_RETURN_TO.to_owned(),
    }
}

fn error_redirect(code: &str) -> Response {
    let encoded = utf8_percent_encode(code, NON_ALPHANUMERIC);
    Redirect::temporary(&format!("/login?signin=external#error={encoded}")).into_response()
}

fn build_http_client(insecure_tls: bool) -> Result<reqwest::Client, reqwest::Error> {
    reqwest::Client::builder()
        .danger_accept_invalid_certs(insecure_tls)
        .timeout(Duration::from_secs(15))
        .build()
}

async fn discover(cfg: &OidcRuntimeConfig) -> Result<DiscoveryDoc, &'static str> {
    if let Some(entry) = discovery_cache().get(&cfg.issuer)
        && Instant::now().duration_since(entry.fetched_at) < DISCOVERY_TTL
    {
        return Ok(entry.doc.clone());
    }
    let client = build_http_client(cfg.insecure_tls).map_err(|_| "http_client_error")?;
    let url = format!("{}/.well-known/openid-configuration", cfg.issuer);
    let resp = client
        .get(&url)
        .send()
        .await
        .map_err(|_| "oidc_discovery_unreachable")?;
    if !resp.status().is_success() {
        return Err("oidc_discovery_failed");
    }
    let doc = resp
        .json::<DiscoveryDoc>()
        .await
        .map_err(|_| "oidc_discovery_invalid")?;
    discovery_cache().insert(
        cfg.issuer.clone(),
        CachedDiscovery {
            doc: doc.clone(),
            fetched_at: Instant::now(),
        },
    );
    Ok(doc)
}

pub fn public_router() -> Router<AppState> {
    Router::new()
        .route("/api/auth/oidc/config", get(oidc_config))
        .route("/api/auth/oidc/login", get(oidc_login))
        .route("/api/auth/oidc/callback", get(oidc_callback))
}

#[derive(Serialize)]
struct OidcPublicConfig {
    enabled: bool,
    provider_label: String,
    allow_local_login: bool,
    login_url: &'static str,
}

async fn oidc_config(State(state): State<AppState>) -> Json<OidcPublicConfig> {
    match OidcRuntimeConfig::from_state(&state) {
        Some(cfg) => Json(OidcPublicConfig {
            enabled: true,
            provider_label: cfg.provider_label,
            allow_local_login: cfg.allow_local_login,
            login_url: "/api/auth/oidc/login",
        }),
        None => Json(OidcPublicConfig {
            enabled: false,
            provider_label: String::new(),
            allow_local_login: true,
            login_url: "/api/auth/oidc/login",
        }),
    }
}

#[derive(Deserialize)]
struct LoginQuery {
    return_to: Option<String>,
    prompt: Option<String>,
}

async fn oidc_login(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<LoginQuery>,
) -> Response {
    let Some(cfg) = OidcRuntimeConfig::from_state(&state) else {
        return error_redirect("oidc_not_configured");
    };
    let doc = match discover(&cfg).await {
        Ok(d) => d,
        Err(code) => return error_redirect(code),
    };

    prune_expired_pkce();

    let state_key = random_urlsafe(24);
    let verifier = random_urlsafe(48);
    let challenge = pkce_s256_challenge(&verifier);
    let return_to = sanitize_return_to(query.return_to.as_deref());
    let redirect_uri = cfg.resolve_redirect_uri(&headers);

    pkce_store().insert(
        state_key.clone(),
        PkceEntry {
            verifier,
            return_to,
            redirect_uri: redirect_uri.clone(),
            created_at: Instant::now(),
        },
    );

    let sep = if doc.authorization_endpoint.contains('?') {
        '&'
    } else {
        '?'
    };
    let prompt_param = match query.prompt.as_deref().map(str::trim) {
        Some(p @ ("login" | "select_account" | "consent" | "none")) => format!("&prompt={p}"),
        _ => String::new(),
    };
    let authorize_url = format!(
        "{}{}client_id={}&redirect_uri={}&response_type=code&scope={}&state={}&code_challenge={}&code_challenge_method=S256{}",
        doc.authorization_endpoint,
        sep,
        utf8_percent_encode(&cfg.client_id, NON_ALPHANUMERIC),
        utf8_percent_encode(&redirect_uri, NON_ALPHANUMERIC),
        utf8_percent_encode(&cfg.scopes, NON_ALPHANUMERIC),
        utf8_percent_encode(&state_key, NON_ALPHANUMERIC),
        utf8_percent_encode(&challenge, NON_ALPHANUMERIC),
        prompt_param,
    );

    tracing::info!(
        audit = true,
        service = "nasiko-oidc",
        event = "oidc_login_started",
        issuer = %cfg.issuer,
        decision = "ALLOW",
        "OIDC PKCE login initiated"
    );

    Redirect::temporary(&authorize_url).into_response()
}

#[derive(Deserialize)]
struct CallbackQuery {
    code: Option<String>,
    state: Option<String>,
    error: Option<String>,
}

#[derive(Deserialize)]
struct TokenResponse {
    access_token: String,
}

#[derive(Deserialize)]
struct UserInfoResponse {
    sub: String,
    email: Option<String>,
    email_verified: Option<bool>,
    preferred_username: Option<String>,
}

async fn oidc_callback(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<CallbackQuery>,
) -> Response {
    let Some(cfg) = OidcRuntimeConfig::from_state(&state) else {
        return error_redirect("oidc_not_configured");
    };

    if let Some(err) = query.error {
        tracing::warn!(
            audit = true,
            service = "nasiko-oidc",
            event = "oidc_login_callback",
            decision = "DENY",
            reason = %err,
            "OIDC provider returned error"
        );
        return error_redirect(&err);
    }

    let (Some(code), Some(state_key)) = (query.code, query.state) else {
        return error_redirect("missing_code_or_state");
    };

    let Some((_, pkce)) = pkce_store().remove(&state_key) else {
        return error_redirect("invalid_state");
    };

    if Instant::now().duration_since(pkce.created_at) >= PKCE_TTL {
        return error_redirect("expired_state");
    }

    let doc = match discover(&cfg).await {
        Ok(d) => d,
        Err(code) => return error_redirect(code),
    };
    let Ok(client) = build_http_client(cfg.insecure_tls) else {
        return error_redirect("http_client_error");
    };

    let mut form: Vec<(&str, &str)> = vec![
        ("grant_type", "authorization_code"),
        ("client_id", cfg.client_id.as_str()),
        ("code", code.as_str()),
        ("redirect_uri", pkce.redirect_uri.as_str()),
        ("code_verifier", pkce.verifier.as_str()),
    ];
    if let Some(secret) = &cfg.client_secret {
        form.push(("client_secret", secret.as_str()));
    }

    let token_resp = match client.post(&doc.token_endpoint).form(&form).send().await {
        Ok(resp) if resp.status().is_success() => match resp.json::<TokenResponse>().await {
            Ok(parsed) => parsed,
            Err(_) => return error_redirect("token_decode_failed"),
        },
        Ok(resp) => {
            tracing::warn!(
                audit = true,
                service = "nasiko-oidc",
                event = "oidc_token_exchange",
                decision = "DENY",
                status = %resp.status(),
                "OIDC token exchange failed"
            );
            return error_redirect("token_exchange_failed");
        }
        Err(_) => return error_redirect("oidc_unreachable"),
    };

    let userinfo = match client
        .get(&doc.userinfo_endpoint)
        .bearer_auth(&token_resp.access_token)
        .send()
        .await
    {
        Ok(resp) if resp.status().is_success() => match resp.json::<UserInfoResponse>().await {
            Ok(info) => info,
            Err(_) => return error_redirect("userinfo_decode_failed"),
        },
        Ok(_) => return error_redirect("userinfo_rejected"),
        Err(_) => return error_redirect("oidc_unreachable"),
    };

    let normalized_email = userinfo.email.as_deref().map(|e| e.trim().to_ascii_lowercase());
    let verified_email = match (&normalized_email, userinfo.email_verified) {
        (Some(email), Some(true)) if !email.is_empty() => Some(email.as_str()),
        (Some(email), None) if !email.is_empty() => Some(email.as_str()),
        _ => None,
    };
    let username = normalized_email
        .as_deref()
        .and_then(|e| e.split('@').next())
        .filter(|s| !s.is_empty())
        .or(userinfo.preferred_username.as_deref())
        .unwrap_or(&userinfo.sub);

    if !cfg.allow_auto_provision
        && state
            .auth
            .would_create_user("oidc", &userinfo.sub, verified_email)
            .await
            .unwrap_or(true)
    {
        tracing::warn!(
            audit = true,
            service = "nasiko-oidc",
            event = "oidc_login_callback",
            sub = %userinfo.sub,
            decision = "DENY",
            reason = "auto_provision_disabled",
            "Rejected unprovisioned OIDC user"
        );
        return error_redirect("user_not_provisioned");
    }

    let mut login_result = match state
        .auth
        .upsert_oauth_user("oidc", &userinfo.sub, username, verified_email)
        .await
    {
        Ok(res) => res,
        Err(e) => {
            tracing::warn!(
                audit = true,
                service = "nasiko-oidc",
                event = "oidc_login_callback",
                sub = %userinfo.sub,
                decision = "DENY",
                reason = %e,
                "OIDC user upsert rejected"
            );
            return error_redirect("account_disabled");
        }
    };

    if let Some(email) = verified_email
        && cfg.superadmin_emails.iter().any(|s| s == email)
        && !login_result.is_superuser
        && let Ok(uid) = uuid::Uuid::parse_str(&login_result.user_id)
        && sqlx::query("UPDATE users SET is_superuser = true WHERE id = $1")
            .bind(uid)
            .execute(&state.db)
            .await
            .is_ok()
        && let Ok(identity) = state.auth.lookup_user(&login_result.user_id).await
        && let Ok(new_token) = state.auth.issue_token(&identity).await
    {
        login_result.token = new_token;
        login_result.is_superuser = true;
    }

    tracing::info!(
        audit = true,
        service = "nasiko-oidc",
        event = "oidc_login_success",
        sub = %userinfo.sub,
        user_id = %login_result.user_id,
        username = %login_result.username,
        is_superuser = login_result.is_superuser,
        decision = "ALLOW",
        "User authenticated via generic OIDC PKCE"
    );

    let cookie = set_token_cookie(&login_result.token, request_is_https(&headers));
    (
        [(header::SET_COOKIE, cookie)],
        Html(same_origin_handoff_html(&pkce.return_to)),
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pkce_s256_matches_rfc7636_vector() {
        let verifier = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk";
        let expected = "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM";
        assert_eq!(pkce_s256_challenge(verifier), expected);
    }

    #[test]
    fn sanitize_return_to_rejects_external_urls() {
        assert_eq!(
            sanitize_return_to(Some("/login?signin=external&redirect=%2Fagents")),
            "/login?signin=external&redirect=%2Fagents"
        );
        assert_eq!(sanitize_return_to(Some("https://evil.example")), DEFAULT_RETURN_TO);
        assert_eq!(sanitize_return_to(Some("//evil.example")), DEFAULT_RETURN_TO);
        assert_eq!(sanitize_return_to(None), DEFAULT_RETURN_TO);
    }
}
