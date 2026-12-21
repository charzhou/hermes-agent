//! Pure batch operations on ordinary Python message containers.
//!
//! Never stringify or round-trip through JSON: order, arbitrary-width integers,
//! lone surrogates, and opaque SDK payloads have to survive a structural copy.
//! An unsupported input returns None so Python can apply its general rules.

use std::collections::HashSet;

use crate::text_ops::estimate_tokens_rough_impl;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyFloat, PyInt, PyList, PyString};

/// Match _estimate_message_tokens for exact {role: str, content: str} rows.
/// Any additional key or non-UTF-8 string requires the full Python estimator.
#[pyfunction]
pub fn estimate_text_batch(messages: &Bound<'_, PyList>) -> Option<usize> {
    let mut total = 0;
    for row in messages.iter() {
        let fields = row.cast_exact::<PyDict>().ok()?;
        if fields.len() != 2 {
            return None;
        }
        total += 6;
        for (key, value) in fields.iter() {
            match key.cast_exact::<PyString>().ok()?.to_str().ok()? {
                "role" | "content" => {}
                _ => return None,
            }
            let text = value.cast_exact::<PyString>().ok()?.to_str().ok()?;
            total += estimate_tokens_rough_impl(text);
        }
    }
    Some(total)
}

fn scalar(value: &Bound<'_, PyAny>) -> bool {
    value.is_exact_instance_of::<PyString>()
        || value.is_none()
        || value.is_exact_instance_of::<PyInt>()
        || value.is_exact_instance_of::<PyBool>()
        || value.is_exact_instance_of::<PyFloat>()
        || value.is_exact_instance_of::<PyBytes>()
}

// A schema has stricter requirements than message replay. The provider
// helpers preserve aliases and normalize nullable unions and surrogates, so
// any of those cases must keep their original Python conversion.
fn clone_container<'py, const SCHEMA: bool>(
    value: &Bound<'py, PyAny>,
    depth: usize,
    seen: &mut Option<HashSet<usize>>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    if depth >= 48 {
        return Ok(None);
    }
    if let Some(seen) = seen.as_mut()
        && !seen.insert(value.as_ptr() as usize)
    {
        return Ok(None);
    }
    if let Ok(fields) = value.cast_exact::<PyDict>() {
        let copy = fields.copy()?;
        for (key, item) in fields.iter() {
            if SCHEMA {
                match key
                    .cast_exact::<PyString>()
                    .ok()
                    .and_then(|s| s.to_str().ok())
                {
                    Some("anyOf" | "oneOf") | None => return Ok(None),
                    _ => {}
                }
            } else if !key.is_exact_instance_of::<PyString>() {
                return Ok(None);
            }
            if SCHEMA
                && let Ok(text) = item.cast_exact::<PyString>()
                && text.to_str().is_err()
            {
                return Ok(None);
            }
            if !scalar(&item) {
                let Some(child) = clone_container::<SCHEMA>(&item, depth + 1, seen)? else {
                    return Ok(None);
                };
                copy.set_item(key, child)?;
            }
        }
        return Ok(Some(copy.into_any()));
    }
    if let Ok(items) = value.cast_exact::<PyList>() {
        let copy = items.get_slice(0, items.len());
        for (index, item) in items.iter().enumerate() {
            if SCHEMA
                && let Ok(text) = item.cast_exact::<PyString>()
                && text.to_str().is_err()
            {
                return Ok(None);
            }
            if !scalar(&item) {
                let Some(child) = clone_container::<SCHEMA>(&item, depth + 1, seen)? else {
                    return Ok(None);
                };
                copy.set_item(index, child)?;
            }
        }
        return Ok(Some(copy.into_any()));
    }
    Ok(None)
}

/// Same semantics as clone_message_for_send (aliases are independently detached).
#[pyfunction]
pub fn clone_message_batch<'py>(rows: &Bound<'py, PyList>) -> PyResult<Option<Bound<'py, PyAny>>> {
    clone_container::<false>(rows.as_any(), 0, &mut None)
}

/// A public history snapshot must preserve aliases. Leave repeated references
/// and cycles for Python's memoized deepcopy, including cross-row references.
#[pyfunction]
pub fn snapshot_message_batch<'py>(
    rows: &Bound<'py, PyList>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    clone_container::<false>(
        rows.as_any(),
        0,
        &mut Some(HashSet::with_capacity(rows.len() + 1)),
    )
}

/// Plain rows need neither tool replay conversion nor surrogate replacement.
/// Decline the entire batch if any row needs a protocol-specific transform.
#[pyfunction]
pub fn clean_chat_batch<'py>(rows: &Bound<'py, PyList>) -> PyResult<Option<Bound<'py, PyList>>> {
    let result = PyList::empty(rows.py());
    for row in rows.iter() {
        let Ok(fields) = row.cast_exact::<PyDict>() else {
            return Ok(None);
        };
        if fields.len() != 2 {
            return Ok(None);
        }
        for (key, value) in fields.iter() {
            let Some(text) = value
                .cast_exact::<PyString>()
                .ok()
                .and_then(|s| s.to_str().ok())
            else {
                return Ok(None);
            };
            match key
                .cast_exact::<PyString>()
                .ok()
                .and_then(|k| k.to_str().ok())
            {
                Some("content") => {}
                Some("role") if matches!(text, "system" | "developer" | "user" | "assistant") => {}
                _ => return Ok(None),
            }
        }
        result.append(fields.copy()?)?;
    }
    Ok(Some(result))
}

/// Return a detached, already wire-safe schema or delegate to Python.
#[pyfunction]
pub fn copy_clean_schema<'py>(value: &Bound<'py, PyDict>) -> PyResult<Option<Bound<'py, PyAny>>> {
    clone_container::<true>(value.as_any(), 0, &mut Some(HashSet::new()))
}
