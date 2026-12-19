//! O(N) pre-indexed fuzzy patch line-matching strategies returning exact Python char spans.

use memchr::memmem;

/// Convert a UTF-8 byte index vector into Python Unicode scalar (char) indices in one linear pass.
#[inline]
fn line_char_offsets(content: &str) -> (Vec<&str>, Vec<usize>, usize) {
    let lines: Vec<&str> = content.split('\n').collect();
    let mut starts: Vec<usize> = Vec::with_capacity(lines.len() + 1);
    let mut pos: usize = 0;
    for line in &lines {
        starts.push(pos);
        let char_len = if line.is_ascii() {
            line.len()
        } else {
            line.chars().count()
        };
        pos += char_len + 1; // +1 for '\n'
    }
    starts.push(pos);
    let total_chars = if content.is_ascii() {
        content.len()
    } else {
        content.chars().count()
    };
    (lines, starts, total_chars)
}

#[inline]
fn span_for_lines(starts: &[usize], total_chars: usize, start_line: usize, end_line: usize) -> (usize, usize) {
    let s = starts[start_line];
    let e = starts[end_line].saturating_sub(1).min(total_chars);
    (s, e)
}

/// Strategy 1: exact non-overlapping occurrences, returning Python char spans.
pub fn find_exact_spans(content: &str, pattern: &str) -> Vec<(usize, usize)> {
    if pattern.is_empty() {
        return Vec::new();
    }
    let finder = memmem::Finder::new(pattern.as_bytes());
    let content_bytes = content.as_bytes();
    let pat_len = pattern.len();
    let mut byte_spans: Vec<(usize, usize)> = Vec::new();
    let mut offset = 0usize;
    while offset <= content_bytes.len() {
        match finder.find(&content_bytes[offset..]) {
            Some(rel) => {
                let start = offset + rel;
                let end = start + pat_len;
                byte_spans.push((start, end));
                offset = end;
            }
            None => break,
        }
    }
    if byte_spans.is_empty() || content.is_ascii() {
        return byte_spans;
    }
    // Map UTF-8 byte offsets to char offsets in a single forward scan.
    let pat_chars = pattern.chars().count();
    let mut out = Vec::with_capacity(byte_spans.len());
    let mut last_byte = 0usize;
    let mut last_char = 0usize;
    for (bs, _be) in byte_spans {
        last_char += content[last_byte..bs].chars().count();
        last_byte = bs;
        out.push((last_char, last_char + pat_chars));
    }
    out
}

/// Strategy 2: line-trimmed matching (equivalent to ``line.strip()`` per line).
pub fn find_line_trimmed_spans(content: &str, pattern: &str) -> Vec<(usize, usize)> {
    let (lines, starts, total_chars) = line_char_offsets(content);
    let pat_lines: Vec<&str> = pattern.split('\n').map(|l| l.trim()).collect();
    let n = pat_lines.len();
    if n == 0 || n > lines.len() {
        return Vec::new();
    }
    // Normalize each content line ONCE (O(L)) instead of per sliding window (O(L*n)).
    let norm_lines: Vec<&str> = lines.iter().map(|l| l.trim()).collect();
    let first = pat_lines[0];
    let last = pat_lines[n - 1];
    let mut out = Vec::new();
    for i in 0..=(norm_lines.len() - n) {
        if norm_lines[i] == first
            && norm_lines[i + n - 1] == last
            && norm_lines[i..i + n] == pat_lines[..]
        {
            out.push(span_for_lines(&starts, total_chars, i, i + n));
        }
    }
    out
}

/// Strategy 4: indentation-flexible matching (equivalent to ``line.lstrip()`` per line).
pub fn find_indent_flexible_spans(content: &str, pattern: &str) -> Vec<(usize, usize)> {
    let (lines, starts, total_chars) = line_char_offsets(content);
    let pat_lines: Vec<&str> = pattern.split('\n').map(|l| l.trim_start()).collect();
    let n = pat_lines.len();
    if n == 0 || n > lines.len() {
        return Vec::new();
    }
    let norm_lines: Vec<&str> = lines.iter().map(|l| l.trim_start()).collect();
    let first = pat_lines[0];
    let last = pat_lines[n - 1];
    let mut out = Vec::new();
    for i in 0..=(norm_lines.len() - n) {
        if norm_lines[i] == first
            && norm_lines[i + n - 1] == last
            && norm_lines[i..i + n] == pat_lines[..]
        {
            out.push(span_for_lines(&starts, total_chars, i, i + n));
        }
    }
    out
}

/// Strategy 6: trimmed-boundary matching (strip first & last line only).
pub fn find_trimmed_boundary_spans(content: &str, pattern: &str) -> Vec<(usize, usize)> {
    let (lines, starts, total_chars) = line_char_offsets(content);
    let raw_pat: Vec<&str> = pattern.split('\n').collect();
    let n = raw_pat.len();
    if n == 0 || n > lines.len() {
        return Vec::new();
    }
    let first_pat = raw_pat[0].trim();
    let last_pat = raw_pat[n - 1].trim();
    let mut out = Vec::new();
    for i in 0..=(lines.len() - n) {
        if lines[i].trim() != first_pat {
            continue;
        }
        if n > 1 && lines[i + n - 1].trim() != last_pat {
            continue;
        }
        let mut mid_ok = true;
        for k in 1..n.saturating_sub(1) {
            if lines[i + k] != raw_pat[k] {
                mid_ok = false;
                break;
            }
        }
        if mid_ok {
            out.push(span_for_lines(&starts, total_chars, i, i + n));
        }
    }
    out
}
