//! Fast CamelCase word splitting, thread-local cached Snowball English stemming,
//! and single-call batch catalog indexing for BM25 Tool Search.

use rust_stemmers::{Algorithm, Stemmer};
use std::cell::RefCell;
use std::collections::HashMap;

const STEM_CACHE_LIMIT: usize = 16_384;

thread_local! {
    static STEM_STATE: RefCell<(Stemmer, HashMap<String, String>)> = RefCell::new((
        Stemmer::create(Algorithm::English),
        HashMap::with_capacity(512),
    ));
}

/// Keep in sync with tool_search._words_python: CamelCase ASCII words and
/// single characters plus overlapping pairs within each run of Han text.
pub fn split_words(text: &str) -> Vec<String> {
    if text.is_empty() {
        return Vec::new();
    }
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut out: Vec<String> = Vec::with_capacity(len / 5 + 1);
    let mut start: Option<usize> = None;
    let mut previous_han: Option<usize> = None;

    let mut i = 0usize;
    while i < len {
        let b = bytes[i];
        if !b.is_ascii() {
            if let Some(s) = start.take() {
                out.push(text[s..i].to_ascii_lowercase());
            }
            let ch = text[i..].chars().next().unwrap();
            let end = i + ch.len_utf8();
            if matches!(ch as u32, 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF
                | 0x20000..=0x2EE5F | 0x2F800..=0x2FA1F | 0x30000..=0x3347F)
            {
                if let Some(s) = previous_han {
                    out.push(text[s..end].to_owned());
                }
                out.push(ch.to_string());
                previous_han = Some(i);
            } else {
                previous_han = None;
            }
            i = end;
            continue;
        }
        previous_han = None;
        if b.is_ascii_alphanumeric() {
            if let Some(s) = start {
                let prev = bytes[i - 1];
                let split_before = if b.is_ascii_uppercase() {
                    (prev.is_ascii_lowercase() || prev.is_ascii_digit())
                        || (prev.is_ascii_uppercase()
                            && i + 1 < len
                            && bytes[i + 1].is_ascii_lowercase())
                } else {
                    false
                };
                if split_before {
                    out.push(text[s..i].to_ascii_lowercase());
                    start = Some(i);
                }
            } else {
                start = Some(i);
            }
        } else if let Some(s) = start.take() {
            out.push(text[s..i].to_ascii_lowercase());
        }
        i += 1;
    }
    if let Some(s) = start {
        out.push(text[s..len].to_ascii_lowercase());
    }
    out
}

#[inline]
fn stem_cached(stemmer: &Stemmer, cache: &mut HashMap<String, String>, word: &str) -> String {
    if !word.is_ascii() {
        return word.to_owned();
    }
    if let Some(hit) = cache.get(word) {
        return hit.clone();
    }
    let stemmed = stemmer.stem(word).into_owned();
    if cache.len() < STEM_CACHE_LIMIT {
        cache.insert(word.to_string(), stemmed.clone());
    }
    stemmed
}

/// Stem a single lowercased ASCII word with the thread-local cached Snowball English stemmer.
#[inline]
pub fn stem_word(word: &str) -> String {
    STEM_STATE.with(|cell| {
        let mut guard = cell.borrow_mut();
        let (ref stemmer, ref mut cache) = *guard;
        stem_cached(stemmer, cache, word)
    })
}

/// Tokenize the query and apply Snowball stemming to English words.
pub fn tokenize_stem(text: &str) -> Vec<String> {
    if text.is_empty() {
        return Vec::new();
    }
    let words = split_words(text);
    if words.is_empty() {
        return Vec::new();
    }
    STEM_STATE.with(|cell| {
        let mut guard = cell.borrow_mut();
        let (ref stemmer, ref mut cache) = *guard;
        words
            .into_iter()
            .map(|w| stem_cached(stemmer, cache, &w))
            .collect()
    })
}

fn build_one_entry_stats(
    stemmer: &Stemmer,
    cache: &mut HashMap<String, String>,
    text_blob: &str,
    search_hint: &str,
    short_name: &str,
) -> (HashMap<String, usize>, HashMap<String, i32>, usize) {
    let mut tf: HashMap<String, usize> = HashMap::with_capacity(24);
    let mut fields: HashMap<String, i32> = HashMap::with_capacity(24);
    let mut total_tf: usize = 0;

    for w in split_words(text_blob) {
        let tok = stem_cached(stemmer, cache, &w);
        *tf.entry(tok.clone()).or_insert(0) += 1;
        fields.entry(tok).or_insert(1);
        total_tf += 1;
    }
    if !search_hint.is_empty() {
        for w in split_words(search_hint) {
            let tok = stem_cached(stemmer, cache, &w);
            *tf.entry(tok.clone()).or_insert(0) += 2;
            fields.insert(tok, 2);
            total_tf += 2;
        }
    }
    if !short_name.is_empty() {
        for w in split_words(short_name) {
            let tok = stem_cached(stemmer, cache, &w);
            *tf.entry(tok.clone()).or_insert(0) += 3;
            fields.insert(tok, 3);
            total_tf += 3;
        }
    }
    (tf, fields, total_tf.max(1))
}

pub fn build_catalog_entry_stats(
    text_blob: &str,
    search_hint: &str,
    short_name: &str,
) -> (HashMap<String, usize>, HashMap<String, i32>, usize) {
    STEM_STATE.with(|cell| {
        let mut guard = cell.borrow_mut();
        let (ref stemmer, ref mut cache) = *guard;
        build_one_entry_stats(stemmer, cache, text_blob, search_hint, short_name)
    })
}

pub fn build_catalog_batch_stats(
    entries: &[(String, String, String)],
) -> Vec<(HashMap<String, usize>, HashMap<String, i32>, usize)> {
    STEM_STATE.with(|cell| {
        let mut guard = cell.borrow_mut();
        let (ref stemmer, ref mut cache) = *guard;
        entries
            .iter()
            .map(|(text_blob, hint, short_name)| {
                build_one_entry_stats(stemmer, cache, text_blob, hint, short_name)
            })
            .collect()
    })
}
