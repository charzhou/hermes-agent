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
    // Exact range match for _CJK_DENSE_RE:
    // [\u3000-\u303f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff\uff00-\uffef]
    matches!(
        cp,
        0x3000..=0x303F
            | 0x3040..=0x30FF
            | 0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xAC00..=0xD7AF
            | 0xF900..=0xFAFF
            | 0xFF00..=0xFFEF
    )
}
