//! Single-pass text & token estimation utilities.

/// Rough token estimate matching ``hermes_core.providers.metadata.estimate_tokens_rough``:
/// CJK/Hangul/Kana/Fullwidth chars (~1 token/char) + ceil(remaining UTF-8 bytes / 4).
#[inline]
pub fn estimate_tokens_rough_impl(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    if text.is_ascii() {
        return (text.len() + 3) / 4;
    }
    let mut cjk_count: usize = 0;
    let mut non_cjk_utf8_bytes: usize = 0;
    for ch in text.chars() {
        let cp = ch as u32;
        if is_cjk_dense(cp) {
            cjk_count += 1;
        } else {
            non_cjk_utf8_bytes += ch.len_utf8();
        }
    }
    cjk_count + (non_cjk_utf8_bytes + 3) / 4
}

#[inline]
fn is_cjk_dense(cp: u32) -> bool {
    // Match hermes_core.providers.metadata._CJK_DENSE_RE.
    matches!(
        cp,
        0x1100..=0x11FF
            | 0x2E80..=0x9FFF
            | 0xA960..=0xA97F
            | 0xAC00..=0xD7AF
            | 0xF900..=0xFAFF
            | 0xFF00..=0xFFEF
    )
}
