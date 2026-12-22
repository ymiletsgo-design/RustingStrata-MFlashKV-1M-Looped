//! During loading, a device part can share an mHC router only when both of its roles match.
//! Its buffer contains an immutable bias plus temporary output; keep attention and FFN separate.
use crate::weights::{Tensor, Weights};
use std::cell::RefCell;
use std::collections::HashMap;

pub(super) type Cache<T> = RefCell<HashMap<(&'static str, usize, usize), T>>;

pub(super) fn cached<'a, T: Clone>(
    cache: &Cache<T>, weights: &Weights<'a>, il: usize, prefix: &'static str,
    build: impl FnOnce(&str, &Tensor<'a>) -> anyhow::Result<T>,
) -> anyhow::Result<T> {
    let matrix_name = format!("{prefix}.weight");
    let bias_name = format!("{prefix}.bias");
    let (matrix_block, _) = weights.layer_source(il, &matrix_name);
    let (bias_block, direct_bias) = weights.layer_source(il, &bias_name);
    let key = (prefix, matrix_block, bias_block);
    if let Some(router) = cache.borrow().get(&key) { return Ok(router.clone()); }
    let bias = direct_bias.map_or_else(|| weights.get(&format!("blk.{bias_block}.{bias_name}")), Ok)?;
    // The existing per-part tensor cache inside build can reuse a matrix across different biases.
    let router = build(&matrix_name, &bias)?;
    cache.borrow_mut().insert(key, router.clone());
    Ok(router)
}

#[cfg(test)]
mod tests;
