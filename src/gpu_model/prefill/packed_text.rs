//! One host output buffer for one chunk. No GPU/cache/slot/PLE state is accessible here.

use std::{collections::TryReserveError, error::Error, fmt};

#[derive(Debug)]
pub(super) enum PackError { SizeOverflow, Reserve(TryReserveError) }

impl fmt::Display for PackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SizeOverflow => f.write_str("prefill text packing: chunk size overflow"),
            Self::Reserve(err) => write!(f, "prefill text packing: {err}"),
        }
    }
}

impl Error for PackError {}

/// `Ok(None)` means the optimization doesn't apply to this row layout.
/// A capacity error is fatal to this chunk: do not retry an equal or larger stock allocation.
/// `width` is Model::embed's configured width, not the HC-expanded width.
/// The source width must match exactly, even in release. All ways to decline happen
/// before invoking the writer; no partially packed result can reach the GPU.
pub(super) fn try_pack(
    tokens: &[u32], max_rows: usize, width: usize, source_width: usize, copies: usize,
    mut write: impl FnMut(u32, &mut [f32]),
) -> Result<Option<Vec<f32>>, PackError> {
    if width == 0 || source_width != width || copies == 0 || tokens.len() > max_rows {
        return Ok(None);
    }
    let stride = width.checked_mul(copies).ok_or(PackError::SizeOverflow)?;
    let total = stride.checked_mul(tokens.len()).ok_or(PackError::SizeOverflow)?;
    let mut out = Vec::new();
    out.try_reserve_exact(total).map_err(PackError::Reserve)?;
    for &token in tokens {
        let start = out.len();
        let end = start + width; // bounded by the checked total above
        out.resize(end, 0.0); // Model::embed starts with an equally sized, zero-filled row
        write(token, &mut out[start..end]);
        for _ in 1..copies {
            out.extend_from_within(start..end);
        }
    }
    Ok(Some(out))
}

#[cfg(test)]
mod tests {
    use super::{try_pack, PackError};

    #[test]
    fn hostpack_preserves_bits_and_row_order_for_hc_and_clamped_repeated_tokens() {
        let tokens = [7, 0, 7, u32::MAX, 1, 0, 2];
        let row = |tk: u32, j: usize| {
            let tk = tk.min(7);
            f32::from_bits([0x80000000, 0x7fc080af, 0x3f800000+tk, tk, 0xff800000][j % 5])
        };
        for width in [1, 4, 5, 65] {
            for copies in [1, 2, 4] {
                let mut written = Vec::new();
                let got = try_pack(&tokens, tokens.len(), width, width, copies, |tk, out| {
                    assert_eq!(out.len(), width);
                    assert!(out.iter().all(|v| v.to_bits() == 0));
                    written.push(tk);
                    for (j, e) in out.iter_mut().enumerate() { *e = row(tk, j); }
                }).unwrap().unwrap();
                let want: Vec<u32> = tokens.iter().flat_map(|&tk| {
                    (0..width).map(|j| row(tk,j).to_bits()).collect::<Vec<_>>().repeat(copies)
                }).collect();
                assert_eq!(got.into_iter().map(f32::to_bits).collect::<Vec<_>>(), want);
                assert_eq!(written, tokens);
            }
        }
    }

    #[test]
    fn hostpack_refuses_wrong_width_chunk_overrun_zero_and_unrepresentable_sizes_before_writes() {
        let t = [2, 3];
        let must_not_write = |_, _: &mut [f32]| panic!("invalid pack wrote a row");
        for (limit, width, source, copies) in [
            (2,3,2,1), (2,3,4,1), (2,0,0,1), (2,3,3,0), (1,3,3,1),
        ] {
            assert!(try_pack(&t,limit,width,source,copies,must_not_write).unwrap().is_none());
        }
        for (width, copies) in [(usize::MAX,2), (usize::MAX/2+1,1)] {
            assert!(matches!(try_pack(&t,2,width,width,copies,must_not_write), Err(PackError::SizeOverflow)));
        }
        // Element count fits usize, byte count cannot be represented by Vec. Never binds RAM.
        let width=isize::MAX as usize / 4;
        assert!(matches!(try_pack(&t,2,width,width,1,must_not_write), Err(PackError::Reserve(_))));
    }

    #[test]
    fn hostpack_accepts_empty_and_partial_chunks() {
        assert!(try_pack(&[],0,7,7,1,|_, _| unreachable!()).unwrap().unwrap().is_empty());
        assert_eq!(try_pack(&[5],4,2,2,2,|t,v| v[1] = t as f32).unwrap().unwrap(), [0.,5.,0.,5.]);
    }
}
