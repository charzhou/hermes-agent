//! Native Rust/PyO3 hot-path accelerator for ``hermes_core``.
//!
//! Strictly pure functions with lazy immutable ``LazyLock`` regex tables:
//! - ZERO import-time side effects (no files written, no threads spawned, no env reads).
//! - Zero-copy return (``None`` when unchanged) on redaction fast paths.
//! - Releases the Python GIL on heavy text scanning / redaction / fuzzy matching workloads.

mod approval;
mod bm25;
mod messages;
mod patch;
mod redaction;
mod text_ops;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::HashMap;

const GIL_RELEASE_THRESHOLD: usize = 512;

#[pyfunction]
#[pyo3(signature = (text, extra_secrets=vec![], code_file=false, file_read=false, secret_file=false, redact_url_credentials=false))]
fn redact_text_fast(
    py: Python<'_>,
    text: &str,
    extra_secrets: Vec<String>,
    code_file: bool,
    file_read: bool,
    secret_file: bool,
    redact_url_credentials: bool,
) -> Option<String> {
    if text.len() >= GIL_RELEASE_THRESHOLD {
        py.detach(|| {
            redaction::redact_text_opt(
                text,
                &extra_secrets,
                code_file,
                file_read,
                secret_file,
                redact_url_credentials,
            )
        })
    } else {
        redaction::redact_text_opt(
            text,
            &extra_secrets,
            code_file,
            file_read,
            secret_file,
            redact_url_credentials,
        )
    }
}

#[pyfunction]
#[pyo3(signature = (text, extra_secrets=vec![], urls=false))]
fn redact_for_egress_fast(
    py: Python<'_>,
    text: &str,
    extra_secrets: Vec<String>,
    urls: bool,
) -> Option<String> {
    if text.len() >= GIL_RELEASE_THRESHOLD {
        py.detach(|| redaction::redact_for_egress_opt(text, &extra_secrets, urls))
    } else {
        redaction::redact_for_egress_opt(text, &extra_secrets, urls)
    }
}

#[pyfunction]
fn is_secret_field_name_fast(key: &str) -> bool {
    redaction::is_secret_field_name_impl(key)
}

#[pyfunction]
fn detect_hardline_fast(command: &str) -> (bool, Option<&'static str>) {
    match approval::detect_hardline_impl(command) {
        Some(desc) => (true, Some(desc)),
        None => (false, None),
    }
}

#[pyfunction]
fn detect_command_risk_fast(command: &str) -> (bool, Option<&'static str>) {
    approval::detect_command_risk_impl(command)
}

#[pyfunction]
fn env_has_subst_fast(val: &str) -> bool {
    approval::env_has_subst_impl(val)
}

#[pyfunction]
fn scan_env_values_fast(
    py: Python<'_>,
    values: Vec<String>,
) -> Vec<(usize, &'static str, Option<&'static str>)> {
    if values.len() >= 8 {
        py.detach(|| approval::scan_env_values_impl(&values))
    } else {
        approval::scan_env_values_impl(&values)
    }
}

#[pyfunction]
#[pyo3(signature = (content, scope="context"))]
fn scan_for_threats_fast(py: Python<'_>, content: &str, scope: &str) -> PyResult<Vec<String>> {
    let res = if content.len() >= GIL_RELEASE_THRESHOLD {
        py.detach(|| approval::scan_for_threats_impl(content, scope))
    } else {
        approval::scan_for_threats_impl(content, scope)
    };
    res.map_err(PyValueError::new_err)
}

#[pyfunction]
fn split_words_fast(text: &str) -> Vec<String> {
    bm25::split_words(text)
}

#[pyfunction]
fn stem_word_fast(word: &str) -> String {
    bm25::stem_word(word)
}

#[pyfunction]
fn tokenize_stem_fast(text: &str) -> Vec<String> {
    bm25::tokenize_stem(text)
}

#[pyfunction]
fn build_catalog_entry_stats_fast(
    text_blob: &str,
    search_hint: &str,
    short_name: &str,
) -> (HashMap<String, usize>, HashMap<String, i32>, usize) {
    bm25::build_catalog_entry_stats(text_blob, search_hint, short_name)
}

#[pyfunction]
fn build_catalog_batch_stats_fast(
    entries: Vec<(String, String, String)>,
) -> Vec<(HashMap<String, usize>, HashMap<String, i32>, usize)> {
    bm25::build_catalog_batch_stats(&entries)
}

#[pyfunction]
fn find_exact_spans_fast(py: Python<'_>, content: &str, pattern: &str) -> Vec<(usize, usize)> {
    if content.len() >= GIL_RELEASE_THRESHOLD {
        py.detach(|| patch::find_exact_spans(content, pattern))
    } else {
        patch::find_exact_spans(content, pattern)
    }
}

#[pyfunction]
fn find_line_trimmed_spans_fast(py: Python<'_>, content: &str, pattern: &str) -> Vec<(usize, usize)> {
    if content.len() >= GIL_RELEASE_THRESHOLD {
        py.detach(|| patch::find_line_trimmed_spans(content, pattern))
    } else {
        patch::find_line_trimmed_spans(content, pattern)
    }
}

#[pyfunction]
fn find_indent_flexible_spans_fast(py: Python<'_>, content: &str, pattern: &str) -> Vec<(usize, usize)> {
    if content.len() >= GIL_RELEASE_THRESHOLD {
        py.detach(|| patch::find_indent_flexible_spans(content, pattern))
    } else {
        patch::find_indent_flexible_spans(content, pattern)
    }
}

#[pyfunction]
fn find_trimmed_boundary_spans_fast(py: Python<'_>, content: &str, pattern: &str) -> Vec<(usize, usize)> {
    if content.len() >= GIL_RELEASE_THRESHOLD {
        py.detach(|| patch::find_trimmed_boundary_spans(content, pattern))
    } else {
        patch::find_trimmed_boundary_spans(content, pattern)
    }
}

#[pyfunction]
fn estimate_tokens_rough_fast(text: &str) -> usize {
    text_ops::estimate_tokens_rough_impl(text)
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(redact_text_fast, m)?)?;
    m.add_function(wrap_pyfunction!(redact_for_egress_fast, m)?)?;
    m.add_function(wrap_pyfunction!(is_secret_field_name_fast, m)?)?;
    m.add_function(wrap_pyfunction!(detect_hardline_fast, m)?)?;
    m.add_function(wrap_pyfunction!(detect_command_risk_fast, m)?)?;
    m.add_function(wrap_pyfunction!(env_has_subst_fast, m)?)?;
    m.add_function(wrap_pyfunction!(scan_env_values_fast, m)?)?;
    m.add_function(wrap_pyfunction!(scan_for_threats_fast, m)?)?;
    m.add_function(wrap_pyfunction!(split_words_fast, m)?)?;
    m.add_function(wrap_pyfunction!(stem_word_fast, m)?)?;
    m.add_function(wrap_pyfunction!(tokenize_stem_fast, m)?)?;
    m.add_function(wrap_pyfunction!(build_catalog_entry_stats_fast, m)?)?;
    m.add_function(wrap_pyfunction!(build_catalog_batch_stats_fast, m)?)?;
    m.add_function(wrap_pyfunction!(find_exact_spans_fast, m)?)?;
    m.add_function(wrap_pyfunction!(find_line_trimmed_spans_fast, m)?)?;
    m.add_function(wrap_pyfunction!(find_indent_flexible_spans_fast, m)?)?;
    m.add_function(wrap_pyfunction!(find_trimmed_boundary_spans_fast, m)?)?;
    m.add_function(wrap_pyfunction!(estimate_tokens_rough_fast, m)?)?;
    m.add_function(wrap_pyfunction!(messages::estimate_text_batch, m)?)?;
    m.add_function(wrap_pyfunction!(messages::clone_message_batch, m)?)?;
    m.add_function(wrap_pyfunction!(messages::snapshot_message_batch, m)?)?;
    m.add_function(wrap_pyfunction!(messages::clean_chat_batch, m)?)?;
    m.add_function(wrap_pyfunction!(messages::copy_clean_schema, m)?)?;
    Ok(())
}
