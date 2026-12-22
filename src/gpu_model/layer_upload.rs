//! Immutable layer tensors cached for one device part during model loading.

use crate::weights::{Tensor, Weights};
use std::cell::RefCell;
use std::collections::HashMap;

/// A virtual override must neither replace its physical block nor be hidden by that block's upload.
pub(super) fn cached<'a, T: Clone>(
    cache: &RefCell<HashMap<(usize, String), T>>, weights: &Weights<'a>, il: usize, suffix: &str,
    upload: impl FnOnce(&Tensor<'a>) -> anyhow::Result<T>,
) -> anyhow::Result<T> {
    let (source, direct) = weights.layer_source(il, suffix);
    let key = (source, suffix.to_owned());
    if let Some(value) = cache.borrow().get(&key) { return Ok(value.clone()); }
    let raw = direct.map_or_else(|| weights.get(&format!("blk.{source}.{suffix}")), Ok)?;
    let value = upload(&raw)?;
    cache.borrow_mut().insert(key, value.clone());
    Ok(value)
}

#[cfg(test)]
mod tests;
