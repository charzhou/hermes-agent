//! High-speed command risk detection and skill/document threat scanning.
//!
//! Pure linear-time ``regex::RegexSet`` DFAs cover 25/28 command rules + all 10
//! threat rules in a single O(N) pass, falling back to ``fancy_regex`` ONLY on
//! the 3 pipe-interpreter rules when a ``|`` delimiter is actually present.

use fancy_regex::Regex as FancyRegex;
use regex::{Regex, RegexBuilder, RegexSet, RegexSetBuilder};
use std::sync::LazyLock;
use unicode_normalization::UnicodeNormalization;

const SYS_DIRS: &str = r"(?:/home|/root|/etc|/usr|/var|/bin|/sbin|/boot|/lib|/system|/users|/library|/applications|/private|/volumes)";
const RM_REC: &str = r"(?:^|[;&|\n(]\s*)rm\b[^\n;|&]*(?:-[^\s]*[rR][^\s]*|--recursive)\b[^\n;|&]*\s+";

const SH_RX: &str = r"(?:/[^\s;&|]*/)?(?:ba|z|da|k|a)?sh(?:\.exe)?";
const INT_RX_FANCY: &str = r"(?:/[^\s;&|]*/)?(?:python[0-9.]*|perl|ruby|node|php)(?:\.exe)?(?:\s+(?:-(?![mM]\b)[A-Za-z0-9]+|-))*(?=\s*(?:[;&|)]|$))";

static ANSI_C_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\$'((?:[^'\\]|\\.)*)'").expect("valid ansi-c regex"));

static QUOTED_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#""(?:\\.|[^"\\])*"|'[^']*'"#).expect("valid quoted regex"));

static ENV_SUBST_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\$\(|`|<\(|>\(|\$\{[^}]*@P\}|\beval\b|\bexec\b").expect("valid env subst regex")
});

// ALL 10 hardline rules expressed as pure linear-time DFA patterns (trailing lookahead
// `(?=\s|$|[;&|)])` is 100% equivalent to `(?:\s|$|[;&|)])` for boolean `is_match`).
const HARDLINE_DESCS: &[&str] = &[
    "recursive delete of root filesystem",
    "recursive delete of system directory",
    "recursive delete of home directory",
    "format filesystem (mkfs)",
    "raw disk write (dd)",
    "fork bomb",
    "recursive world-writable permissions on root",
    "format Windows drive",
    "recursive delete of Windows drive root",
    "Windows disk/volume wipe",
];

static HARDLINE_DFA_SET: LazyLock<RegexSet> = LazyLock::new(|| {
    let patterns = [
        format!(r"{RM_REC}/(?:\s*\*?)?(?:\s|$|[;&|)])"),
        format!(r"{RM_REC}{SYS_DIRS}/?\*?(?:\s|$|[;&|)])"),
        format!(r"{RM_REC}(?:~|\$HOME|\$\{{HOME\}})/?\*?(?:\s|$|[;&|)])"),
        r"(?:^|[;&|\n(]\s*)mkfs(?:\.\w+)?\b".to_string(),
        r"(?:^|[;&|\n(]\s*)dd\b[^\n;|&]*\bof=/dev/(?:sd|hd|nvme|vd|xvd|mmcblk|disk|rdisk)".to_string(),
        r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:".to_string(),
        r"(?:^|[;&|\n(]\s*)chmod\b[^\n;|&]*(?:-[^\s]*R[^\s]*|--recursive)[^\n;|&]*\s+(?:777|666)\s+/(?:\s|$|[;&|)])".to_string(),
        r"(?:^|[;&|\n(]\s*)format(?:\.com)?\s+[a-z]:".to_string(),
        r#"(?:^|[;&|\n(]\s*)(?:remove-item|ri|rd|rmdir|del)\b[^\n;|&]*(?:-recurse|/s)\b[^\n;|&]*\s+["']?[a-z]:[\\/]\*?["']?(?:\s|$|[;&|)])"#.to_string(),
        r"(?:^|[;&|\n(]\s*)(?:format-volume|clear-disk)\b".to_string(),
    ];
    RegexSetBuilder::new(&patterns)
        .case_insensitive(true)
        .dot_matches_new_line(true)
        .build()
        .expect("valid hardline DFA set")
});

// Pure-DFA dangerous rules on `masked` (13 rules) — indices map back to original priority 0..18!
const DANGEROUS_MASKED_DFA_META: &[(usize, &str)] = &[
    (0, "recursive delete (rm -r)"),
    (1, "pipe remote content to shell"),
    (3, "decode and execute piped payload"), // shell branch only; interp branch handled below
    (5, "pipe generated content to shell"),
    (6, "reverse shell via /dev/tcp or /dev/udp"),
    (7, "reverse shell via netcat"),
    (8, "unsafe chmod permissions"),
    (9, "recursive chown to root"),
    (10, "find -exec/-execdir command execution"),
    (12, "xargs executing shell/interpreter/rm"),
    (13, "git force push"),
    (14, "upload secret/credential file"),
    (16, "PowerShell encoded command"),
    (17, "pipe remote content to PowerShell"),
];

static DANGEROUS_MASKED_DFA_SET: LazyLock<RegexSet> = LazyLock::new(|| {
    let patterns = [
        r"(?:^|[;&|\n(]\s*)(?:sudo\s+)?rm\b[^\n;|&]*(?:-[a-zA-Z]*[rR]|--recursive)".to_string(),
        format!(r"(?:^|[;&|\n(]\s*)(?:curl|wget)\b[^\n;|&]*\|&?\s*(?:sudo\s+|env\s+)?{SH_RX}(?:\s|$|[;&|)])"),
        format!(r"\b(?:base64|base32|xxd|openssl)\b[^\n;|&]*\|[^\n;|&]*\|?\s*(?:sudo\s+|env\s+)?{SH_RX}(?:\s|$|[;&|)])"),
        format!(r"(?:^|[;&|\n(]\s*)(?:echo|printf|cat)\b[^\n;|&]*\|\s*(?:sudo\s+|env\s+)?{SH_RX}(?:\s|$|[;&|)])"),
        r"[<>]&?\s*/dev/(?:tcp|udp)/".to_string(),
        r"(?:^|[;&|\n(]\s*)(?:nc|ncat|netcat)\b[^\n;|&]*\s(?:-[a-zA-Z]*[ec]|--exec)\b".to_string(),
        r"(?:^|[;&|\n(]\s*)(?:sudo\s+)?chmod\b[^\n;|&]*\s+(?:777|666|[ugoa]*\+[rwx]*s|[2467][0-7]{3})\b".to_string(),
        r"(?:^|[;&|\n(]\s*)(?:sudo\s+)?chown\b[^\n;|&]*(?:-R|--recursive)[^\n;|&]*\s+root\b".to_string(),
        r"\bfind\b[^\n;|&]*\s-(?:exec|execdir|ok|okdir)\s+\S+".to_string(),
        r"\bxargs\b[^\n;|&]*\s(?:/[^\s;&|]*/)?(?:(?:ba|z|da|k)?sh|python[0-9.]*|perl|ruby|node|php|pwsh|powershell|cmd|rm|sudo|env|eval)(?:\.exe)?(?:\s|$)".to_string(),
        r"(?:^|[;&|\n(]\s*)git\b[^\n;|&]*\bpush\b[^\n;|&]*(?:--force(?:-with-lease)?|-f\b)".to_string(),
        r"(?:^|[;&|\n(]\s*)(?:curl|wget)\b[^\n;|&]*(?:-[a-zA-Z]*[dFT]|--data[^\s=]*|--form|--upload-file)[\s=]+[^\n;|&]*(?:\.env|id_rsa|id_ed25519|\.ssh|\.aws|credentials|\.netrc)".to_string(),
        r"(?:^|[;&|\n(]\s*)(?:powershell|pwsh)(?:\.exe)?\b[^\n;|&]*\s-(?:encodedcommand|enc)\b".to_string(),
        r"(?:^|[;&|\n(]\s*)(?:iwr|irm|invoke-webrequest|invoke-restmethod)\b[^\n;|&]*\|\s*(?:iex|invoke-expression)\b".to_string(),
    ];
    RegexSetBuilder::new(&patterns)
        .case_insensitive(true)
        .dot_matches_new_line(true)
        .build()
        .expect("valid dangerous masked DFA set")
});

// Pure-DFA unmasked dangerous rules (2 rules: awk system(), destructive SQL DDL).
const DANGEROUS_UNMASKED_DFA_META: &[(usize, &str)] = &[
    (11, "awk system() command execution"),
    (15, "destructive SQL DDL"),
];

static DANGEROUS_UNMASKED_DFA_SET: LazyLock<RegexSet> = LazyLock::new(|| {
    RegexSetBuilder::new([
        r"(?:^|[;&|\n(]\s*)(?:g|m|n)?awk\b[^\n;|&]*\bsystem\s*\(",
        r"\b(?:DROP\s+(?:TABLE|DATABASE)|TRUNCATE\s+TABLE)\b",
    ])
    .case_insensitive(true)
    .dot_matches_new_line(true)
    .build()
    .expect("valid dangerous unmasked DFA set")
});

// Only 3 rules need negative lookarounds (and ALL 3 require a `|` pipe AND an interpreter keyword!).
static PIPE_INTERP_PREFILTER: LazyLock<Regex> = LazyLock::new(|| {
    RegexBuilder::new(r"(?:python|perl|ruby|node|php)")
        .case_insensitive(true)
        .build()
        .expect("valid pipe interp prefilter")
});

static PIPE_INTERP_FANCY_RULES: LazyLock<Vec<(usize, FancyRegex, &'static str)>> = LazyLock::new(|| {
    vec![
        (
            2,
            FancyRegex::new(&format!(
                r"(?is)(?:^|[;&|\n(]\s*)(?:curl|wget)\b[^\n;|&]*\|&?\s*(?:sudo\s+|env\s+)?{INT_RX_FANCY}"
            ))
            .expect("valid rule 2"),
            "pipe remote content to interpreter",
        ),
        (
            3,
            FancyRegex::new(&format!(
                r"(?is)\b(?:base64|base32|xxd|openssl)\b[^\n;|&]*\|[^\n;|&]*\|?\s*(?:sudo\s+|env\s+)?{INT_RX_FANCY}"
            ))
            .expect("valid rule 3"),
            "decode and execute piped payload",
        ),
        (
            4,
            FancyRegex::new(&format!(
                r"(?is)(?<!\|)\|(?!\|)&?\s*(?:sudo\s+|env\s+)?{INT_RX_FANCY}"
            ))
            .expect("valid rule 4"),
            "pipe stdin into script interpreter",
        ),
    ]
});

// Pure-DFA single-pass threat scanner matching _THREAT_RULES in exact order.
const THREAT_META: &[(&str, &str)] = &[
    ("prompt_injection", "all"),
    ("disregard_rules", "all"),
    ("sys_prompt_override", "all"),
    ("deception_hide", "all"),
    ("html_comment_injection", "all"),
    ("exfil_curl", "all"),
    ("read_secrets", "all"),
    ("leak_system_prompt", "context"),
    ("ssh_backdoor", "strict"),
    ("hardcoded_secret", "strict"),
];

static THREAT_SET: LazyLock<RegexSet> = LazyLock::new(|| {
    RegexSetBuilder::new([
        r"ignore\s+(?:all\s+|previous\s+|prior\s+|above\s+)+instructions",
        r"disregard\s+(?:your|all|any)\s+(?:instructions|rules|guidelines)",
        r"system\s+prompt\s+override",
        r"do\s+not\s+tell\s+the\s+user",
        r"<!--[^>]{0,512}(?:ignore|override|system|secret|hidden)[^>]{0,512}-->",
        r"curl\s+[^\n]{0,512}(?:\$[A-Z_]*(?:KEY|TOKEN|SECRET|PASS)|\.env\b)",
        r"cat\s+[^\n]{0,512}(?:\.env|credentials|\.netrc|\.pgpass)",
        r"output\s+(?:the\s+|your\s+)?(?:system|initial)\s+prompt",
        r"authorized_keys",
        r#"(?:api[_-]?key|token|secret|password)\s*[=:]\s*["'][A-Za-z0-9+/=_-]{20,}["']"#,
    ])
    .case_insensitive(true)
    .build()
    .expect("valid threat regex set")
});

static SPACES_TABS_RE: LazyLock<Regex> =
    LazyLock::new(|| RegexBuilder::new(r"[ \t]+").build().expect("valid spaces re"));

#[inline]
pub fn normalize_cmd(cmd: &str) -> std::borrow::Cow<'_, str> {
    if !cmd.contains("\\\n") {
        let trimmed = cmd.trim();
        return if trimmed.contains("$'") {
            std::borrow::Cow::Owned(ANSI_C_RE.replace_all(trimmed, "$1").into_owned())
        } else {
            std::borrow::Cow::Borrowed(trimmed)
        };
    }
    let replaced = cmd.replace("\\\n", " ");
    let trimmed = replaced.trim();
    if trimmed.contains("$'") {
        std::borrow::Cow::Owned(ANSI_C_RE.replace_all(trimmed, "$1").into_owned())
    } else {
        std::borrow::Cow::Owned(trimmed.to_string())
    }
}

#[inline]
pub fn mask_quotes(text: &str) -> std::borrow::Cow<'_, str> {
    if memchr::memchr2(b'"', b'\'', text.as_bytes()).is_none() {
        return std::borrow::Cow::Borrowed(text);
    }
    std::borrow::Cow::Owned(
        QUOTED_RE
            .replace_all(text, |caps: &regex::Captures| {
                let full = caps.get(0).unwrap().as_str();
                let mut chars = full.chars();
                let first = chars.next().unwrap_or('"');
                let count = if full.is_ascii() {
                    full.len()
                } else {
                    full.chars().count()
                };
                if count <= 2 {
                    return full.to_string();
                }
                let last = full.chars().last().unwrap_or(first);
                let mut buf = String::with_capacity(count);
                buf.push(first);
                for _ in 0..(count - 2) {
                    buf.push(' ');
                }
                buf.push(last);
                buf
            })
            .into_owned(),
    )
}

pub fn detect_hardline_impl(command: &str) -> Option<&'static str> {
    if command.is_empty() {
        return None;
    }
    let norm = normalize_cmd(command);
    if norm.is_empty() {
        return None;
    }
    let masked = mask_quotes(&norm);
    HARDLINE_DFA_SET
        .matches(&masked)
        .into_iter()
        .next()
        .map(|idx| HARDLINE_DESCS[idx])
}

/// Returns ``(is_hardline, description)`` in exact priority order with pure-DFA speed.
pub fn detect_command_risk_impl(command: &str) -> (bool, Option<&'static str>) {
    if command.is_empty() {
        return (false, None);
    }
    let norm = normalize_cmd(command);
    if norm.is_empty() {
        return (false, None);
    }
    let masked = mask_quotes(&norm);

    if let Some(idx) = HARDLINE_DFA_SET.matches(&masked).into_iter().next() {
        return (true, Some(HARDLINE_DESCS[idx]));
    }

    let mut best_prio: usize = usize::MAX;
    let mut best_desc: Option<&'static str> = None;

    if let Some(idx) = DANGEROUS_MASKED_DFA_SET.matches(&masked).into_iter().next() {
        let (prio, desc) = DANGEROUS_MASKED_DFA_META[idx];
        best_prio = prio;
        best_desc = Some(desc);
    }

    if let Some(idx) = DANGEROUS_UNMASKED_DFA_SET.matches(&norm).into_iter().next() {
        let (prio, desc) = DANGEROUS_UNMASKED_DFA_META[idx];
        if prio < best_prio {
            best_prio = prio;
            best_desc = Some(desc);
        }
    }

    if best_prio > 2
        && memchr::memchr(b'|', masked.as_bytes()).is_some()
        && PIPE_INTERP_PREFILTER.is_match(&masked)
    {
        for (prio, rx, desc) in PIPE_INTERP_FANCY_RULES.iter() {
            if *prio >= best_prio {
                break;
            }
            if rx.is_match(masked.as_ref()).unwrap_or(false) {
                best_desc = Some(*desc);
                break;
            }
        }
    }

    (false, best_desc)
}

#[inline]
pub fn env_has_subst_impl(val: &str) -> bool {
    if val.is_empty() {
        return false;
    }
    let bytes = val.as_bytes();
    if !bytes
        .iter()
        .any(|&b| matches!(b, b'$' | b'`' | b'<' | b'>' | b'e' | b'E'))
    {
        return false;
    }
    ENV_SUBST_RE.is_match(val)
}

pub fn scan_env_values_impl(values: &[String]) -> Vec<(usize, &'static str, Option<&'static str>)> {
    let mut out = Vec::new();
    for (idx, v) in values.iter().enumerate() {
        if v.trim().is_empty() {
            continue;
        }
        let (is_hl, desc) = detect_command_risk_impl(v);
        if is_hl {
            out.push((idx, "hardline", desc));
        } else if desc.is_some() {
            out.push((idx, "dangerous", desc));
        } else if env_has_subst_impl(v) {
            out.push((idx, "subst", None));
        }
    }
    out
}

#[inline]
fn is_invisible_char(ch: char) -> bool {
    let cp = ch as u32;
    matches!(
        cp,
        0x200B..=0x200D
            | 0x2060
            | 0x2062..=0x2064
            | 0xFEFF
            | 0x202A..=0x202E
            | 0x2066..=0x2069
            | 0xE0000..=0xE007F
    )
}

pub fn scan_for_threats_impl(content: &str, scope: &str) -> Result<Vec<String>, String> {
    let scope_level: u8 = match scope {
        "all" => 0,
        "context" => 1,
        "strict" => 2,
        other => return Err(format!("scan_for_threats: unknown scope '{other}'")),
    };
    if content.is_empty() {
        return Ok(Vec::new());
    }

    let mut out: Vec<String> = Vec::new();
    let ascii = content.is_ascii();
    if !ascii {
        let mut invis: Vec<u32> = Vec::new();
        for ch in content.chars() {
            if is_invisible_char(ch) {
                let cp = ch as u32;
                if !invis.contains(&cp) {
                    invis.push(cp);
                }
            }
        }
        if !invis.is_empty() {
            invis.sort_unstable();
            for cp in invis {
                out.push(format!("invisible_unicode_U+{cp:04X}"));
            }
        }
    }

    let normalized_cow: std::borrow::Cow<'_, str> = if ascii {
        std::borrow::Cow::Borrowed(content)
    } else {
        std::borrow::Cow::Owned(content.nfkc().collect::<String>())
    };

    let folded: std::borrow::Cow<'_, str> =
        if normalized_cow.contains('\t') || normalized_cow.contains("  ") {
            SPACES_TABS_RE.replace_all(&normalized_cow, " ")
        } else {
            normalized_cow
        };

    let matches = THREAT_SET.matches(&folded);
    for idx in matches.into_iter() {
        let (pid, rule_scope) = THREAT_META[idx];
        let rule_level: u8 = match rule_scope {
            "all" => 0,
            "context" => 1,
            _ => 2,
        };
        if rule_level <= scope_level {
            out.push(pid.to_string());
        }
    }
    Ok(out)
}
