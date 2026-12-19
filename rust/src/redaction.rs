//! Bit-for-bit high-throughput secret redaction engine for ``hermes_core.runtime.redaction``.
//!
//! Zero-copy fast path (returns ``None`` when input is clean) + SIMD ``AhoCorasick``
//! prefiltering so non-secret lines and non-secret outputs skip regex work completely.

use aho_corasick::{AhoCorasick, AhoCorasickBuilder};
use base64::{Engine as _, engine::general_purpose::STANDARD as B64_STD};
use memchr::memmem;
use regex::{Regex, RegexBuilder};
use std::borrow::Cow;
use std::collections::HashSet;
use std::sync::LazyLock;

const PREFIX_SUBSTRINGS: &[&str] = &[
    "sk-ant-",
    "sk-",
    "AKIA",
    "ASIA",
    "AIza",
    "ghp_",
    "gho_",
    "ghs_",
    "github_pat_",
];

static PREFIX_AC: LazyLock<AhoCorasick> =
    LazyLock::new(|| AhoCorasick::new(PREFIX_SUBSTRINGS).expect("valid prefix AC"));

// Superset SIMD prefilter: every secret field name MUST contain one of these 8 roots!
static SECRET_FIELD_ROOT_AC: LazyLock<AhoCorasick> = LazyLock::new(|| {
    AhoCorasickBuilder::new()
        .ascii_case_insensitive(true)
        .build([
            "key",
            "token",
            "secret",
            "pass",
            "cred",
            "auth",
            "bearer",
            "cookie",
        ])
        .expect("valid secret field root AC")
});

static PREFIX_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?:sk-ant-[A-Za-z0-9_-]{10,}|sk-[A-Za-z0-9_-](?:\.?[A-Za-z0-9_-]){9,}|AKIA[A-Z0-9]{16}|ASIA[A-Z0-9]{16}|AIza[A-Za-z0-9_-]{30,}|gh[pos]_[A-Za-z0-9]{10,}|github_pat_[A-Za-z0-9_]{10,})",
    )
    .expect("valid prefix re")
});

static PRIVATE_KEY_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"-----BEGIN[A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END[A-Z0-9 ]*PRIVATE KEY-----")
        .expect("valid private key re")
});

static JWT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{4,}(?:\.[A-Za-z0-9_=-]{4,})?")
        .expect("valid jwt re")
});

static AUTH_HEADER_RE: LazyLock<Regex> = LazyLock::new(|| {
    RegexBuilder::new(r#"((?:Proxy-)?Authorization\s*:\s*)(Bearer\s+|Basic\s+|Token\s+)?([^\s"',;]+)"#)
        .case_insensitive(true)
        .build()
        .expect("valid auth header re")
});

static SECRET_HEADER_RE: LazyLock<Regex> = LazyLock::new(|| {
    RegexBuilder::new(
        r#"((?:x-api-key|x-goog-api-key|api-key|apikey|x-api-token|x-auth-token|x-access-token|set-cookie|cookie)\s*:\s*)([^\r\n;"']+)"#,
    )
    .case_insensitive(true)
    .build()
    .expect("valid secret header re")
});

static SECRET_HEADER_AC: LazyLock<AhoCorasick> = LazyLock::new(|| {
    AhoCorasickBuilder::new()
        .ascii_case_insensitive(true)
        .build([
            "x-api-key",
            "x-goog-api-key",
            "api-key",
            "apikey",
            "x-api-token",
            "x-auth-token",
            "x-access-token",
            "set-cookie",
            "cookie",
        ])
        .expect("valid secret header AC")
});

static BEARER_RESIDUE_RE: LazyLock<Regex> = LazyLock::new(|| {
    RegexBuilder::new(r"Bearer\s+(?:\[[^\]]+\]|[A-Za-z0-9._~+/-]{20,}=*)")
        .case_insensitive(true)
        .build()
        .expect("valid bearer residue re")
});

static BASIC_RESIDUE_RE: LazyLock<Regex> = LazyLock::new(|| {
    RegexBuilder::new(r"Basic\s+[A-Za-z0-9+/]{16,}={0,2}")
        .case_insensitive(true)
        .build()
        .expect("valid basic residue re")
});

static URL_SPAN_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"[A-Za-z][A-Za-z0-9+.-]*://[^\s"'<>`]+"#).expect("valid url span re")
});

static URL_USERINFO_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"([A-Za-z][A-Za-z0-9+.-]*://[^/\s?#@":]+:)([^@\s/"']+)(@)"#)
        .expect("valid url userinfo re")
});

static STRICT_URL_PARAM_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"([?#&;])([A-Za-z0-9_.~+%\-]+)=([^#&;\s"'<>]+)"#)
        .expect("valid strict url param re")
});

static STRICT_URL_USERINFO_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"//[^/\s?#@"]+@"#).expect("valid strict url userinfo re"));

static CLI_FLAG_AC: LazyLock<AhoCorasick> = LazyLock::new(|| {
    AhoCorasickBuilder::new()
        .ascii_case_insensitive(true)
        .build([
            "-pass",
            "-token",
            "-api",
            "-client",
            "-access",
            "-auth",
            "-session",
            "-secret",
            "-bearer",
            "-credential",
        ])
        .expect("valid cli flag AC")
});

static CLI_FLAG_RE: LazyLock<Regex> = LazyLock::new(|| {
    RegexBuilder::new(
        r#"(?P<flag>(?:^|[\s;|&])-{1,2}(?:password|passwd|passphrase|pass|token|api[-_]?key|apikey|client[-_]?secret|access[-_]?key|auth[-_]?token|session[-_]?token|secret|bearer|credential)s?)(?P<sep>\s*=|\s+)(?P<value>"(?:\\.|[^"\\]){1,512}"|'(?:\\.|[^'\\]){1,512}'|[^\s;|&"']+)"#,
    )
    .case_insensitive(true)
    .build()
    .expect("valid cli flag re")
});

static ENV_ASSIGN_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"([A-Za-z_][A-Za-z0-9_.\-]{1,127})\s*=\s*(['"]?)([^\s&'";]+)(['"]?)"#)
        .expect("valid env assign re")
});

static YAML_ASSIGN_RE: LazyLock<Regex> = LazyLock::new(|| {
    RegexBuilder::new(
        r#"(^[ \t]*[A-Za-z_][A-Za-z0-9_.\-]{1,127})(:[ \t]*)("(?:\\[^\r\n]|[^"\\\r\n])*"|'(?:''|[^'\r\n])*'|[^\s&#]+)"#,
    )
    .multi_line(true)
    .build()
    .expect("valid yaml assign re")
});

static JSON_FIELD_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"("([A-Za-z0-9_.\-]{1,128})")\s*:\s*"((?:[^"\\\n]|\\.)+)""#)
        .expect("valid json field re")
});

static REPR_FIELD_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r#"'(?P<key>[A-Za-z_][A-Za-z0-9_.\-]*)'(?P<sep>\s*:\s*)(?:(?P<sp>[bB]?)'(?P<sv>(?:\\.|[^'\\])+)'|(?P<dp>[bB]?)"(?P<dv>(?:\\.|[^"\\])+)")"#,
    )
    .expect("valid repr field re")
});

static REF_VAL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r#"^(?:\$\{(?:env:)?[A-Za-z_$][\w$.]*\}|\$[A-Z_][A-Z0-9_]*|\$env:[A-Za-z_]\w*|\{[A-Za-z_][\w.]*\}|%(?:\([A-Za-z_]\w*\))?s|%[A-Z_][A-Z0-9_]*%|(?:process\.env|import\.meta\.env)\.[A-Za-z_]\w*|\{\{\s*\.?[A-Za-z_][\w.|\s'\[\]-]*\}\}|<[A-Za-z][\w.-]*>)[`)\]},;]*$"#,
    )
    .expect("valid ref val re")
});

static ENV_LOOKUP_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(?:os\.(?:getenv|environ)|process\.env|\$ENV\{)").expect("valid env lookup re")
});

static AUTH_AC: LazyLock<AhoCorasick> = LazyLock::new(|| {
    AhoCorasickBuilder::new()
        .ascii_case_insensitive(true)
        .build(["authorization"])
        .expect("valid auth AC")
});

static BEARER_AC: LazyLock<AhoCorasick> = LazyLock::new(|| {
    AhoCorasickBuilder::new()
        .ascii_case_insensitive(true)
        .build(["bearer "])
        .expect("valid bearer AC")
});

static BASIC_AC: LazyLock<AhoCorasick> = LazyLock::new(|| {
    AhoCorasickBuilder::new()
        .ascii_case_insensitive(true)
        .build(["basic "])
        .expect("valid basic AC")
});

#[inline]
fn is_ident_dash(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
}

#[inline]
fn is_ident_under(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

#[inline]
fn is_ctrl_char(ch: char) -> bool {
    let cp = ch as u32;
    matches!(
        cp,
        0x00..=0x1F | 0x7F..=0x9F | 0x200B..=0x200F | 0x202A..=0x202E | 0x2060..=0x2064
    )
}

#[inline]
fn strip_ctrl(value: &str) -> Cow<'_, str> {
    if value.is_ascii() && !value.bytes().any(|b| b < 0x20 || b == 0x7F) {
        return Cow::Borrowed(value);
    }
    if !value.chars().any(is_ctrl_char) {
        return Cow::Borrowed(value);
    }
    Cow::Owned(value.chars().filter(|&c| !is_ctrl_char(c)).collect())
}

#[inline]
fn mask_token(token: &str) -> String {
    if token.is_empty() {
        return "***".to_string();
    }
    let cleaned = strip_ctrl(token);
    if cleaned.is_empty() {
        return String::new();
    }
    if cleaned.is_ascii() {
        if cleaned.len() < 18 {
            return "***".to_string();
        }
        let mut out = String::with_capacity(13);
        out.push_str(&cleaned[..6]);
        out.push_str("...");
        out.push_str(&cleaned[cleaned.len() - 4..]);
        return out;
    }
    let chars: Vec<char> = cleaned.chars().collect();
    if chars.len() < 18 {
        return "***".to_string();
    }
    let mut out = String::with_capacity(16);
    for &c in &chars[..6] {
        out.push(c);
    }
    out.push_str("...");
    for &c in &chars[chars.len() - 4..] {
        out.push(c);
    }
    out
}

#[inline]
fn mask_nonreusable(token: &str) -> String {
    if !token.is_empty() {
        for &sub in PREFIX_SUBSTRINGS {
            if token.starts_with(sub) {
                return format!("«redacted:{sub}…»");
            }
        }
    }
    "«redacted-secret»".to_string()
}

#[inline]
fn apply_mask(token: &str, file_read: bool) -> String {
    if file_read {
        mask_nonreusable(token)
    } else {
        mask_token(token)
    }
}

#[inline]
pub fn is_secret_field_name_impl(key: &str) -> bool {
    if !SECRET_FIELD_ROOT_AC.is_match(key) {
        return false;
    }
    let folded = key.trim().to_lowercase();
    let norm = folded.replace(['-', '.'], "_");
    const EXACT: &[&str] = &[
        "access_token",
        "refresh_token",
        "id_token",
        "auth_token",
        "session_token",
        "token",
        "api_key",
        "apikey",
        "client_secret",
        "secret",
        "password",
        "passwd",
        "private_key",
        "credential",
        "credentials",
        "authorization",
        "bearer",
        "secret_key",
        "signing_key",
        "master_key",
        "encryption_key",
        "aws_secret_access_key",
        "aws_session_token",
        "x-api-key",
        "x-goog-api-key",
        "x-auth-token",
        "x-access-token",
        "cookie",
        "set-cookie",
    ];
    if EXACT.contains(&folded.as_str()) || EXACT.contains(&norm.as_str()) {
        return true;
    }
    const NON_SECRET_PREFIXES: &[&str] = &[
        "max_",
        "min_",
        "num_",
        "total_",
        "input_",
        "output_",
        "prompt_",
        "completion_",
        "cache_",
        "cached_",
        "reasoning_",
    ];
    if norm.ends_with("tokens") && NON_SECRET_PREFIXES.iter().any(|p| norm.starts_with(p)) {
        return false;
    }
    const SUFFIXES: &[&str] = &[
        "apikey",
        "api_key",
        "token",
        "secret",
        "password",
        "passwd",
        "credential",
        "credentials",
        "private_key",
        "secret_key",
        "signing_key",
        "master_key",
        "encryption_key",
        "access_key",
    ];
    SUFFIXES.iter().any(|s| norm.ends_with(s))
}

#[inline]
fn is_ref(value: &str) -> bool {
    let cleaned = value.trim().trim_matches(|c| c == '"' || c == '\'');
    if cleaned.is_empty() {
        return false;
    }
    // Fast byte precheck: every ref starts with $, {, %, <, p, i
    let first = cleaned.as_bytes()[0];
    if !matches!(first, b'$' | b'{' | b'%' | b'<' | b'p' | b'i') {
        return false;
    }
    REF_VAL_RE.is_match(cleaned)
}

#[inline]
fn skip_val(value: &str) -> bool {
    if value.is_empty() || value == "***" || value.starts_with("«redacted") {
        return true;
    }
    let len = value.len();
    if len <= 5 {
        if value.eq_ignore_ascii_case("true")
            || value.eq_ignore_ascii_case("false")
            || value.eq_ignore_ascii_case("yes")
            || value.eq_ignore_ascii_case("no")
            || value.eq_ignore_ascii_case("on")
            || value.eq_ignore_ascii_case("off")
            || value.eq_ignore_ascii_case("null")
            || value.eq_ignore_ascii_case("none")
        {
            return true;
        }
    }
    let b0 = value.as_bytes()[0];
    if matches!(b0, b'o' | b'p' | b'$') && ENV_LOOKUP_RE.is_match(value) {
        return true;
    }
    is_ref(value)
}

#[inline]
fn is_userinfo_placeholder(val: &str) -> bool {
    val.eq_ignore_ascii_case("password")
        || val.eq_ignore_ascii_case("passwd")
        || val.eq_ignore_ascii_case("pass")
        || val.eq_ignore_ascii_case("pw")
        || val.eq_ignore_ascii_case("pwd")
        || val.eq_ignore_ascii_case("secret")
        || val.eq_ignore_ascii_case("token")
}

fn percent_encode(s: &str, space_as_plus: bool) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        let unreserved = b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~');
        if unreserved {
            out.push(b as char);
        } else if space_as_plus && b == b' ' {
            out.push('+');
        } else {
            const HEX: &[u8; 16] = b"0123456789ABCDEF";
            out.push('%');
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0F) as usize] as char);
        }
    }
    out
}

fn percent_decode_plus(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
        } else if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                out.push((hi << 4) | lo);
                i += 3;
                continue;
            }
            out.push(bytes[i]);
            i += 1;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[inline]
fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn is_sensitive_url_param(name: &str) -> bool {
    let mut decoded = name.to_string();
    for _ in 0..3 {
        let nxt = percent_decode_plus(&decoded);
        if nxt == decoded {
            break;
        }
        decoded = nxt;
    }
    let folded = decoded.to_lowercase().replace('-', "_");
    const PARAMS: &[&str] = &[
        "access_token",
        "refresh_token",
        "id_token",
        "token",
        "api_key",
        "apikey",
        "client_secret",
        "password",
        "auth",
        "jwt",
        "session",
        "secret",
        "key",
        "sig",
        "signature",
    ];
    PARAMS.contains(&folded.as_str()) || is_secret_field_name_impl(&folded)
}

fn json_escape_inner(s: &str, out: &mut String) {
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
}

fn redact_extra_secrets<'a>(mut text: Cow<'a, str>, extra_secrets: &[String], file_read: bool) -> Cow<'a, str> {
    let mut uniq: Vec<&str> = Vec::new();
    let mut seen_s: HashSet<&str> = HashSet::new();
    for s in extra_secrets {
        if s.chars().count() >= 6 && seen_s.insert(s.as_str()) {
            uniq.push(s.as_str());
        }
    }
    uniq.sort_by(|a, b| b.chars().count().cmp(&a.chars().count()).then_with(|| a.cmp(b)));

    for secret in uniq {
        let repl = apply_mask(secret, file_read);
        let b64 = B64_STD.encode(secret.as_bytes());
        let b64_stripped = b64.trim_end_matches('=').to_string();
        let q1 = percent_encode(secret, false);
        let q2 = percent_encode(secret, true);
        let mut seen_v: HashSet<String> = HashSet::new();
        for variant in [secret.to_string(), b64, b64_stripped, q1, q2] {
            if variant.chars().count() >= 6
                && seen_v.insert(variant.clone())
                && memmem::find(text.as_bytes(), variant.as_bytes()).is_some()
            {
                text = Cow::Owned(text.replace(&variant, &repl));
            }
        }
    }
    text
}

fn replace_with_boundary<F>(
    text: &str,
    rx: &Regex,
    check_prev: fn(u8) -> bool,
    check_next: Option<fn(u8) -> bool>,
    mut repl: F,
) -> Option<String>
where
    F: FnMut(&str) -> String,
{
    let bytes = text.as_bytes();
    let mut out: Option<String> = None;
    let mut last = 0usize;
    for m in rx.find_iter(text) {
        let s = m.start();
        let e = m.end();
        if s > 0 && check_prev(bytes[s - 1]) {
            continue;
        }
        if let Some(next_fn) = check_next {
            if e < bytes.len() && next_fn(bytes[e]) {
                continue;
            }
        }
        let buf = out.get_or_insert_with(|| String::with_capacity(text.len()));
        buf.push_str(&text[last..s]);
        buf.push_str(&repl(m.as_str()));
        last = e;
    }
    out.map(|mut buf| {
        buf.push_str(&text[last..]);
        buf
    })
}

#[inline]
fn in_spans(s: usize, e: usize, spans: &[(usize, usize)]) -> bool {
    spans.iter().any(|&(us, ue)| us <= s && e <= ue)
}

fn redact_json_fields(text: &str, file_read: bool) -> Option<String> {
    let mut out: Option<String> = None;
    let mut last = 0usize;
    for caps in JSON_FIELD_RE.captures_iter(text) {
        let key = caps.get(2).unwrap().as_str();
        let val = caps.get(3).unwrap().as_str();
        if !is_secret_field_name_impl(key) || val.contains("://") || skip_val(val) {
            continue;
        }
        let m = caps.get(0).unwrap();
        let buf = out.get_or_insert_with(|| String::with_capacity(text.len()));
        buf.push_str(&text[last..m.start()]);
        buf.push_str(caps.get(1).unwrap().as_str());
        buf.push_str(": \"");
        let masked = apply_mask(val, file_read);
        json_escape_inner(&masked, buf);
        buf.push('"');
        last = m.end();
    }
    out.map(|mut buf| {
        buf.push_str(&text[last..]);
        buf
    })
}

fn redact_repr_fields(text: &str) -> Option<String> {
    let mut out: Option<String> = None;
    let mut last = 0usize;
    for caps in REPR_FIELD_RE.captures_iter(text) {
        let key = caps.name("key").unwrap().as_str();
        let (prefix, q, val) = if let Some(sv) = caps.name("sv") {
            (caps.name("sp").map(|m| m.as_str()).unwrap_or(""), '\'', sv.as_str())
        } else {
            (
                caps.name("dp").map(|m| m.as_str()).unwrap_or(""),
                '"',
                caps.name("dv").unwrap().as_str(),
            )
        };
        if !is_secret_field_name_impl(key) || val.contains("://") || skip_val(val) {
            continue;
        }
        let m = caps.get(0).unwrap();
        let sep = caps.name("sep").unwrap().as_str();
        let buf = out.get_or_insert_with(|| String::with_capacity(text.len()));
        buf.push_str(&text[last..m.start()]);
        buf.push('\'');
        buf.push_str(key);
        buf.push('\'');
        buf.push_str(sep);
        buf.push_str(prefix);
        buf.push(q);
        buf.push_str("***");
        buf.push(q);
        last = m.end();
    }
    out.map(|mut buf| {
        buf.push_str(&text[last..]);
        buf
    })
}

fn redact_env_line(line: &str, spans: &[(usize, usize)], file_read: bool) -> Option<String> {
    let bytes = line.as_bytes();
    let mut out: Option<String> = None;
    let mut last = 0usize;
    for caps in ENV_ASSIGN_RE.captures_iter(line) {
        let m = caps.get(0).unwrap();
        let ms = m.start();
        let me = m.end();
        if ms > 0 && is_ident_under(bytes[ms - 1]) {
            continue;
        }
        let q_open = caps.get(2).map(|x| x.as_str()).unwrap_or("");
        let q_close = caps.get(4).map(|x| x.as_str()).unwrap_or("");
        let (actual_end, q) = if q_open.is_empty() {
            (caps.get(3).unwrap().end(), "")
        } else if q_close == q_open {
            (me, q_open)
        } else {
            continue;
        };
        if !spans.is_empty() && in_spans(ms, actual_end, spans) {
            continue;
        }
        let key = caps.get(1).unwrap().as_str();
        let val = caps.get(3).unwrap().as_str();
        if !is_secret_field_name_impl(key) || val.contains("://") || skip_val(val) {
            continue;
        }
        let buf = out.get_or_insert_with(|| String::with_capacity(line.len()));
        buf.push_str(&line[last..ms]);
        buf.push_str(key);
        buf.push('=');
        buf.push_str(q);
        buf.push_str(&apply_mask(val, file_read));
        buf.push_str(q);
        last = actual_end;
    }
    out.map(|mut buf| {
        buf.push_str(&line[last..]);
        buf
    })
}

fn redact_yaml_line(line: &str, spans: &[(usize, usize)], file_read: bool) -> Option<String> {
    let mut out: Option<String> = None;
    let mut last = 0usize;
    for caps in YAML_ASSIGN_RE.captures_iter(line) {
        let m = caps.get(0).unwrap();
        let ms = m.start();
        let me = m.end();
        let raw_key = caps.get(1).unwrap().as_str();
        let key = raw_key.trim();
        if (!spans.is_empty() && in_spans(ms, me, spans))
            || key.eq_ignore_ascii_case("authorization")
            || key.eq_ignore_ascii_case("proxy-authorization")
            || !is_secret_field_name_impl(key)
        {
            continue;
        }
        let sep = caps.get(2).unwrap().as_str();
        let raw = caps.get(3).unwrap().as_str();
        let (q, inner) = if raw.len() >= 2
            && ((raw.starts_with('"') && raw.ends_with('"'))
                || (raw.starts_with('\'') && raw.ends_with('\'')))
        {
            (&raw[..1], &raw[1..raw.len() - 1])
        } else {
            ("", raw)
        };
        if inner.contains("://") || skip_val(inner) {
            continue;
        }
        let buf = out.get_or_insert_with(|| String::with_capacity(line.len()));
        buf.push_str(&line[last..ms]);
        buf.push_str(raw_key);
        buf.push_str(sep);
        buf.push_str(q);
        buf.push_str(&apply_mask(inner, file_read));
        buf.push_str(q);
        last = me;
    }
    out.map(|mut buf| {
        buf.push_str(&line[last..]);
        buf
    })
}

fn redact_assignments<'a>(mut text: Cow<'a, str>, file_read: bool) -> Cow<'a, str> {
    // SIMD fast-reject: if text contains NONE of the 8 secret field roots, no assignment can match!
    if !SECRET_FIELD_ROOT_AC.is_match(text.as_bytes()) {
        return text;
    }
    let has_colon = memchr::memchr(b':', text.as_bytes()).is_some();
    if has_colon && memchr::memchr(b'"', text.as_bytes()).is_some() {
        if let Some(updated) = redact_json_fields(&text, file_read) {
            text = Cow::Owned(updated);
        }
    }
    if has_colon && memchr::memchr(b'\'', text.as_bytes()).is_some() {
        if let Some(updated) = redact_repr_fields(&text) {
            text = Cow::Owned(updated);
        }
    }

    let has_eq = memchr::memchr(b'=', text.as_bytes()).is_some();
    let has_colon_now = memchr::memchr(b':', text.as_bytes()).is_some();
    if has_eq || has_colon_now {
        let mut out: Option<String> = None;
        let mut start = 0usize;
        let bytes = text.as_bytes();
        while start < bytes.len() {
            let line_start = start;
            let end = match memchr::memchr(b'\n', &bytes[start..]) {
                Some(rel) => start + rel + 1,
                None => bytes.len(),
            };
            let line = &text[line_start..end];
            start = end;

            let line_has_eq = memchr::memchr(b'=', line.as_bytes()).is_some();
            let line_has_colon = memchr::memchr(b':', line.as_bytes()).is_some();
            if (!line_has_eq && !line_has_colon) || !SECRET_FIELD_ROOT_AC.is_match(line.as_bytes()) {
                if let Some(ref mut buf) = out {
                    buf.push_str(line);
                }
                continue;
            }
            let mut spans: Vec<(usize, usize)> = if memmem::find(line.as_bytes(), b"://").is_some() {
                URL_SPAN_RE.find_iter(line).map(|m| (m.start(), m.end())).collect()
            } else {
                Vec::new()
            };

            let mut cur = Cow::Borrowed(line);
            if line_has_eq {
                if let Some(updated) = redact_env_line(&cur, &spans, file_read) {
                    cur = Cow::Owned(updated);
                    if memmem::find(cur.as_bytes(), b"://").is_some() {
                        spans = URL_SPAN_RE.find_iter(&cur).map(|m| (m.start(), m.end())).collect();
                    }
                }
            }
            if memchr::memchr(b':', cur.as_bytes()).is_some() {
                if let Some(updated) = redact_yaml_line(&cur, &spans, file_read) {
                    cur = Cow::Owned(updated);
                }
            }
            if let Cow::Owned(modified) = cur {
                let buf = out.get_or_insert_with(|| {
                    let mut b = String::with_capacity(text.len());
                    b.push_str(&text[..line_start]);
                    b
                });
                buf.push_str(&modified);
            } else if let Some(ref mut buf) = out {
                buf.push_str(line);
            }
        }
        if let Some(buf) = out {
            text = Cow::Owned(buf);
        }
    }
    text
}

/// Returns ``None`` when input required zero modifications (zero-copy fast path!).
pub fn redact_text_opt(
    input: &str,
    extra_secrets: &[String],
    code_file: bool,
    file_read: bool,
    secret_file: bool,
    redact_url_credentials: bool,
) -> Option<String> {
    if input.is_empty() {
        return None;
    }
    let mut text = Cow::Borrowed(input);

    if !extra_secrets.is_empty() {
        text = redact_extra_secrets(text, extra_secrets, file_read);
    }
    if memmem::find(text.as_bytes(), b"-----BEGIN").is_some()
        && memmem::find(text.as_bytes(), b"PRIVATE KEY-----").is_some()
    {
        if let Cow::Owned(s) = PRIVATE_KEY_RE.replace_all(&text, "[REDACTED PRIVATE KEY]") {
            text = Cow::Owned(s);
        }
    }
    if PREFIX_AC.is_match(text.as_bytes()) {
        if let Some(s) = replace_with_boundary(&text, &PREFIX_RE, is_ident_dash, Some(is_ident_dash), |tok| {
            apply_mask(tok, file_read)
        }) {
            text = Cow::Owned(s);
        }
    }
    if AUTH_AC.is_match(text.as_bytes()) {
        let mut out: Option<String> = None;
        let mut last = 0usize;
        for caps in AUTH_HEADER_RE.captures_iter(&text) {
            let val = caps.get(3).unwrap().as_str();
            if skip_val(val) {
                continue;
            }
            let m = caps.get(0).unwrap();
            let buf = out.get_or_insert_with(|| String::with_capacity(text.len()));
            buf.push_str(&text[last..m.start()]);
            buf.push_str(caps.get(1).unwrap().as_str());
            if let Some(p2) = caps.get(2) {
                buf.push_str(p2.as_str());
            }
            buf.push_str(&mask_token(val));
            last = m.end();
        }
        if let Some(mut buf) = out {
            buf.push_str(&text[last..]);
            text = Cow::Owned(buf);
        }
    }
    if !(code_file && !secret_file) {
        text = redact_assignments(text, file_read);
    }
    if memchr::memchr(b'-', text.as_bytes()).is_some() && CLI_FLAG_AC.is_match(text.as_bytes()) {
        let mut out: Option<String> = None;
        let mut last = 0usize;
        for caps in CLI_FLAG_RE.captures_iter(&text) {
            let raw_val = caps.name("value").unwrap().as_str();
            let val = raw_val.trim_matches(|c| c == '\'' || c == '"');
            if skip_val(val) || (!val.is_empty() && val.bytes().all(|b| b.is_ascii_digit())) {
                continue;
            }
            let m = caps.get(0).unwrap();
            let buf = out.get_or_insert_with(|| String::with_capacity(text.len()));
            buf.push_str(&text[last..m.start()]);
            buf.push_str(caps.name("flag").unwrap().as_str());
            buf.push_str(caps.name("sep").unwrap().as_str());
            buf.push_str(&apply_mask(val, file_read));
            last = m.end();
        }
        if let Some(mut buf) = out {
            buf.push_str(&text[last..]);
            text = Cow::Owned(buf);
        }
    }
    if memchr::memchr(b':', text.as_bytes()).is_some() && SECRET_HEADER_AC.is_match(text.as_bytes()) {
        let mut out: Option<String> = None;
        let mut last = 0usize;
        for caps in SECRET_HEADER_RE.captures_iter(&text) {
            let val = caps.get(2).unwrap().as_str().trim();
            if skip_val(val) {
                continue;
            }
            let m = caps.get(0).unwrap();
            let buf = out.get_or_insert_with(|| String::with_capacity(text.len()));
            buf.push_str(&text[last..m.start()]);
            buf.push_str(caps.get(1).unwrap().as_str());
            buf.push_str("***");
            last = m.end();
        }
        if let Some(mut buf) = out {
            buf.push_str(&text[last..]);
            text = Cow::Owned(buf);
        }
    }
    if memmem::find(text.as_bytes(), b"://").is_some() {
        let mut out: Option<String> = None;
        let mut last = 0usize;
        for caps in URL_USERINFO_RE.captures_iter(&text) {
            let pwd = caps.get(2).unwrap().as_str();
            if is_userinfo_placeholder(pwd) || is_ref(pwd) {
                continue;
            }
            let m = caps.get(0).unwrap();
            let buf = out.get_or_insert_with(|| String::with_capacity(text.len()));
            buf.push_str(&text[last..m.start()]);
            buf.push_str(caps.get(1).unwrap().as_str());
            buf.push_str("***");
            buf.push_str(caps.get(3).unwrap().as_str());
            last = m.end();
        }
        if let Some(mut buf) = out {
            buf.push_str(&text[last..]);
            text = Cow::Owned(buf);
        }
    }
    if redact_url_credentials {
        let mut out: Option<String> = None;
        let mut last = 0usize;
        for caps in STRICT_URL_PARAM_RE.captures_iter(&text) {
            let p = caps.get(2).unwrap().as_str();
            if !is_sensitive_url_param(p) {
                continue;
            }
            let m = caps.get(0).unwrap();
            let buf = out.get_or_insert_with(|| String::with_capacity(text.len()));
            buf.push_str(&text[last..m.start()]);
            buf.push_str(caps.get(1).unwrap().as_str());
            buf.push_str(p);
            buf.push_str("=***");
            last = m.end();
        }
        if let Some(mut buf) = out {
            buf.push_str(&text[last..]);
            text = Cow::Owned(buf);
        }
        if memmem::find(text.as_bytes(), b"//").is_some() && memchr::memchr(b'@', text.as_bytes()).is_some() {
            if let Cow::Owned(s) = STRICT_URL_USERINFO_RE.replace_all(&text, "//***:***@") {
                text = Cow::Owned(s);
            }
        }
    }
    if memmem::find(text.as_bytes(), b"eyJ").is_some() {
        if let Some(s) = replace_with_boundary(&text, &JWT_RE, is_ident_dash, None, mask_token) {
            text = Cow::Owned(s);
        }
    }
    match text {
        Cow::Owned(s) => Some(s),
        Cow::Borrowed(_) => None,
    }
}

pub fn redact_for_egress_opt(input: &str, extra_secrets: &[String], urls: bool) -> Option<String> {
    let mut scrubbed: Cow<'_, str> = match redact_text_opt(input, extra_secrets, false, false, false, urls) {
        Some(s) => Cow::Owned(s),
        None => Cow::Borrowed(input),
    };
    if BEARER_AC.is_match(scrubbed.as_bytes()) {
        if let Some(s) = replace_with_boundary(&scrubbed, &BEARER_RESIDUE_RE, is_ident_under, None, |_| {
            "Bearer [redacted]".to_string()
        }) {
            scrubbed = Cow::Owned(s);
        }
    }
    if BASIC_AC.is_match(scrubbed.as_bytes()) {
        if let Some(s) = replace_with_boundary(&scrubbed, &BASIC_RESIDUE_RE, is_ident_under, None, |_| {
            "Basic [redacted]".to_string()
        }) {
            scrubbed = Cow::Owned(s);
        }
    }
    match scrubbed {
        Cow::Owned(s) => Some(s),
        Cow::Borrowed(_) => None,
    }
}
