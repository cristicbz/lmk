//! LMKM container reader for decoder and audio encoder weights.
//!
//! Format layout: `0.."LMKM"`, `4..8` `u32` version (`1 | 2 | 3`), `8..16` `u64` header length
//! `h`, `16..16 + h` JSON header (`{"model_id"?, "config": {...}, "tensors": [...]}`),
//! followed by tensor payloads at 64-byte aligned offsets.

use std::io::Read;

use serde::Deserialize;
use serde::de::DeserializeOwned;

const MAX_HEADER: usize = 16 << 20;
const CHUNK_BYTES: usize = 2 << 20;

/// Errors raised while opening or streaming an LMKM container.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ContainerError {
    /// Missing or invalid `"LMKM"` magic bytes.
    BadMagic,
    /// Unsupported container version number.
    BadVersion(u32),
    /// Container ended before declared header or tensor bounds.
    Truncated,
    /// Underlying reader I/O failure.
    Io(String),
    /// Streaming read cancelled via the caller's progress callback.
    Cancelled,
    /// Malformed or invalid header JSON.
    Json(String),
    /// Required config key or tensor entry was absent.
    Missing(String),
    /// Invalid tensor metadata, dtype, shape, or overlapping range.
    BadTensor(String),
}

impl std::fmt::Display for ContainerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BadMagic => write!(f, "not an LMKM model (bad magic)"),
            Self::BadVersion(v) => write!(f, "unsupported LMKM version {v}"),
            Self::Truncated => write!(f, "model file truncated"),
            Self::Io(s) => write!(f, "model read: {s}"),
            Self::Cancelled => write!(f, "model load cancelled"),
            Self::Json(s) => write!(f, "model header: {s}"),
            Self::Missing(s) => write!(f, "model: missing {s}"),
            Self::BadTensor(s) => write!(f, "model tensor: {s}"),
        }
    }
}

impl std::error::Error for ContainerError {}

/// On-disk tensor payload encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DType {
    /// Canonical int4 matrix (`LMQ4`).
    Lmq4,
    /// Row-wise int8 matrix (`f32` scales followed by row-major `i8`).
    Q8Row,
    /// Little-endian 32-bit float tensor.
    F32,
}

/// Directory metadata for one tensor inside an LMKM container.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct TensorEntry {
    /// Tensor symbol name (for example `"embed"` or `"l0.qkv"`).
    pub name: String,
    /// On-disk encoding type.
    pub dtype: DType,
    /// Tensor dimensions.
    pub shape: Vec<usize>,
    /// Byte offset from container start.
    pub offset: usize,
    /// Payload size in bytes.
    pub nbytes: usize,
}

/// Typed container header parsed from the LMKM JSON block.
#[derive(Clone, Debug, Deserialize)]
pub struct Header<C> {
    /// Optional model identifier embedded in the header.
    #[serde(default)]
    pub model_id: Option<String>,
    /// Model- or encoder-specific configuration block.
    pub config: C,
    /// Tensor directory entries, sorted by offset after validation.
    pub tensors: Vec<TensorEntry>,
}

/// Pull-streams an LMKM container from `reader` in bounded chunks without buffering the full
/// file, invoking `on_progress` with total bytes read (`false` cancels with
/// [`ContainerError::Cancelled`]).
pub fn read_tensors<R: Read, C: DeserializeOwned, S>(
    mut reader: R,
    on_progress: &mut dyn FnMut(usize) -> bool,
    init: impl FnOnce(Option<String>, C, &[TensorEntry]) -> Result<S, ContainerError>,
    mut on_tensor: impl FnMut(&mut S, &TensorEntry, &[u8]) -> Result<(), ContainerError>,
) -> Result<S, ContainerError> {
    let mut prefix = [0u8; 16];
    read_exact_checked(&mut reader, &mut prefix)?;
    let hlen = parse_prefix(prefix)?;
    let hend = 16usize.checked_add(hlen).ok_or(ContainerError::Truncated)?;
    let mut hbytes = vec![0u8; hlen];
    read_exact_checked(&mut reader, &mut hbytes)?;
    let header: Header<C> = parse_header_json(hend, &hbytes)?;
    let entries = header.tensors;
    let mut state = init(header.model_id, header.config, &entries)?;

    let mut pos = hend;
    if !on_progress(pos) {
        return Err(ContainerError::Cancelled);
    }
    let mut buf = Vec::new();
    for entry in &entries {
        while pos < entry.offset {
            let skip = (entry.offset - pos).min(CHUNK_BYTES);
            buf.resize(skip, 0);
            read_exact_checked(&mut reader, &mut buf)?;
            pos += skip;
            if !on_progress(pos) {
                return Err(ContainerError::Cancelled);
            }
        }
        buf.clear();
        let mut read = 0usize;
        while read < entry.nbytes {
            let step = (entry.nbytes - read).min(CHUNK_BYTES);
            buf.resize(read + step, 0);
            read_exact_checked(&mut reader, &mut buf[read..read + step])?;
            read += step;
            pos += step;
            if !on_progress(pos) {
                return Err(ContainerError::Cancelled);
            }
        }
        on_tensor(&mut state, entry, &buf)?;
        buf.clear();
    }
    Ok(state)
}

fn parse_prefix(prefix: [u8; 16]) -> Result<usize, ContainerError> {
    if &prefix[..4] != b"LMKM" {
        return Err(ContainerError::BadMagic);
    }
    let version = u32::from_le_bytes(prefix[4..8].try_into().expect("prefix slice has exact 4-byte width"));
    if !matches!(version, 1..=3) {
        return Err(ContainerError::BadVersion(version));
    }
    let raw_hlen = u64::from_le_bytes(prefix[8..16].try_into().expect("prefix slice has exact 8-byte width"));
    let hlen = usize::try_from(raw_hlen).map_err(|_| ContainerError::BadTensor("header length overflow".into()))?;
    if hlen > MAX_HEADER {
        return Err(ContainerError::BadTensor(format!("header length {hlen} exceeds {MAX_HEADER}")));
    }
    Ok(hlen)
}

fn parse_header_json<C: DeserializeOwned>(hend: usize, hbytes: &[u8]) -> Result<Header<C>, ContainerError> {
    let mut header: Header<C> = serde_json::from_slice(hbytes).map_err(|e| ContainerError::Json(e.to_string()))?;
    for entry in &header.tensors {
        if entry.offset < hend || entry.offset.checked_add(entry.nbytes).is_none() {
            return Err(ContainerError::BadTensor(format!("{}: bad offset", entry.name)));
        }
    }
    header.tensors.sort_by_key(|entry| entry.offset);
    if header.tensors.windows(2).any(|w| w[0].offset.checked_add(w[0].nbytes).is_none_or(|end| end > w[1].offset)) {
        return Err(ContainerError::BadTensor("overlapping tensors".into()));
    }
    Ok(header)
}

fn read_exact_checked<R: Read>(reader: &mut R, buf: &mut [u8]) -> Result<(), ContainerError> {
    reader.read_exact(buf).map_err(|e| {
        if e.kind() == std::io::ErrorKind::UnexpectedEof {
            ContainerError::Truncated
        } else {
            ContainerError::Io(e.to_string())
        }
    })
}

#[cfg(test)]
mod tests {
    use serde::de::IgnoredAny;

    use super::*;

    fn lmkm_bytes(version: u32, json: &[u8]) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"LMKM");
        buf.extend_from_slice(&version.to_le_bytes());
        buf.extend_from_slice(&(json.len() as u64).to_le_bytes());
        buf.extend_from_slice(json);
        buf
    }

    #[test]
    fn header_validation_rejects_corrupt_inputs() {
        let check = |bytes: &[u8]| {
            read_tensors(
                std::io::Cursor::new(bytes),
                &mut |_| true,
                |_id, _cfg: IgnoredAny, _| Ok(()),
                |(), _, _| Ok(()),
            )
        };

        let mut bad_len = Vec::new();
        bad_len.extend_from_slice(b"LMKM");
        bad_len.extend_from_slice(&1u32.to_le_bytes());
        bad_len.extend_from_slice(&u64::MAX.to_le_bytes());
        assert!(check(&bad_len).is_err());

        assert!(matches!(check(b"<!doctype html> "), Err(ContainerError::BadMagic)));
        assert!(matches!(check(&lmkm_bytes(4, b"{}")), Err(ContainerError::BadVersion(4))));

        let neg_off = lmkm_bytes(
            1,
            br#"{"config":{},"tensors":[{"name":"x","dtype":"f32","shape":[1],"offset":-5,"nbytes":4}]}"#,
        );
        assert!(check(&neg_off).is_err());

        let overlap = lmkm_bytes(
            1,
            br#"{"config":{},"tensors":[{"name":"a","dtype":"f32","shape":[2],"offset":256,"nbytes":8},{"name":"b","dtype":"f32","shape":[2],"offset":260,"nbytes":8}]}"#,
        );
        assert!(matches!(check(&overlap), Err(ContainerError::BadTensor(_))));
    }

    #[test]
    fn read_tensors_streams_and_supports_cancellation() {
        let payload_off = 256usize;
        let hdr = format!(
            r#"{{"config":{{}},"tensors":[{{"name":"t","dtype":"f32","shape":[2],"offset":{payload_off},"nbytes":8}}]}}"#
        );
        let mut buf = lmkm_bytes(1, hdr.as_bytes());
        buf.resize(payload_off, 0);
        buf.extend_from_slice(&1.5f32.to_le_bytes());
        buf.extend_from_slice(&2.25f32.to_le_bytes());

        let got = read_tensors(
            std::io::Cursor::new(&buf),
            &mut |_| true,
            |_id, _cfg: IgnoredAny, entries| Ok(Vec::with_capacity(entries.len())),
            |acc, entry, data| {
                acc.push((entry.name.clone(), data.to_vec()));
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].0, "t");
        assert_eq!(got[0].1.len(), 8);

        let cancelled = read_tensors(
            std::io::Cursor::new(&buf),
            &mut |_| false,
            |_id, _cfg: IgnoredAny, _| Ok(()),
            |(), _, _| Ok(()),
        );
        assert_eq!(cancelled, Err(ContainerError::Cancelled));

        let truncated = read_tensors(
            std::io::Cursor::new(&buf[..buf.len() - 3]),
            &mut |_| true,
            |_id, _cfg: IgnoredAny, _| Ok(()),
            |(), _, _| Ok(()),
        );
        assert_eq!(truncated, Err(ContainerError::Truncated));
    }

    #[test]
    fn tokenizer_rejects_corrupt_header_without_oom() {
        let regex = crate::tokenizer::QWEN2_REGEX.as_bytes();
        let mut tbuf = Vec::new();
        tbuf.extend_from_slice(b"LMKT");
        for w in [1u32, u32::MAX, 0, 0, 0, u32::try_from(regex.len()).unwrap()] {
            tbuf.extend_from_slice(&w.to_le_bytes());
        }
        tbuf.extend_from_slice(regex);
        tbuf.extend_from_slice(&3u32.to_le_bytes());
        tbuf.extend_from_slice(b"NFC");
        assert!(matches!(crate::Tokenizer::from_bytes(&tbuf), Err(crate::tokenizer::TokenizerError::Truncated)));
    }
}
