//! Bounded, pure-Rust gzip + SHA-256 verified binary snapshot codec for [`NgramModel`].
//!
//! Layout: `b"OMSNGM\0\0"`, `u32` version (little endian), 32-byte SHA-256 digest of the
//! uncompressed payload, followed by one pure-Rust gzip (`zlib-rs`) frame. Pre-allocation
//! limits (`CS-37`) reject decompression bombs and oversized tables fail-closed.

use std::{
    io::{Read, Write},
    path::Path,
    sync::Arc,
};

use flate2::{Compression, read::GzDecoder, write::GzEncoder};
use oms_contracts::RelativeResourcePath;
use oms_platform_fs_safe::{ConfinedRoot, FsSafeError};
use oms_platform_user::private;
use sha2::{Digest, Sha256};

use crate::{
    error::DevToolsError,
    num::{u32_to_usize, usize_to_u32, usize_to_u64_sat},
    predict::{
        model::{NONE, NgramModel},
        params::NgramParams,
        structures::Followers,
        web::WebPrior,
    },
};

const MAGIC: &[u8; 8] = b"OMSNGM\0\0";

/// Current snapshot binary format version.
pub const SNAPSHOT_VERSION: u32 = 1;

/// Header byte length (`magic[8] + version[4] + sha256[32]`).
const HEADER_LEN: usize = 44;

/// Hard cap on compressed snapshot file reads (16 MiB, `CS-37`).
pub const MAX_SNAPSHOT_COMPRESSED_BYTES: usize = 16 * 1024 * 1024;

/// Hard cap on decompressed snapshot payload bytes (64 MiB, `CS-37`).
pub const MAX_SNAPSHOT_DECOMPRESSED_BYTES: usize = 64 * 1024 * 1024;

struct PayloadWriter {
    buf: Vec<u8>,
}

impl PayloadWriter {
    fn new() -> Self {
        Self {
            buf: Vec::with_capacity(4096),
        }
    }

    fn put_u16(&mut self, value: u16) {
        self.buf.extend_from_slice(&value.to_le_bytes());
    }

    fn put_u32(&mut self, value: u32) {
        self.buf.extend_from_slice(&value.to_le_bytes());
    }

    fn put_len(&mut self, value: usize) -> Result<(), DevToolsError> {
        let len_u32 = usize_to_u32(value, "snapshot_len")?;
        self.put_u32(len_u32);
        Ok(())
    }

    fn put_f64(&mut self, value: f64) {
        self.buf.extend_from_slice(&value.to_le_bytes());
    }

    fn put_text(&mut self, text: &str) {
        let mut end = text.len().min(usize::from(u16::MAX));
        while end > 0 && !text.is_char_boundary(end) {
            end = end.saturating_sub(1);
        }
        let slice = text.get(..end).unwrap_or("");
        let len_u16 = u16::try_from(slice.len()).unwrap_or(u16::MAX);
        self.put_u16(len_u16);
        self.buf.extend_from_slice(slice.as_bytes());
    }
}

struct PayloadReader<'bytes> {
    bytes: &'bytes [u8],
    pos: usize,
}

impl<'bytes> PayloadReader<'bytes> {
    fn take(&mut self, len: usize) -> Result<&'bytes [u8], DevToolsError> {
        let end = self
            .pos
            .checked_add(len)
            .filter(|&end_pos| end_pos <= self.bytes.len())
            .ok_or_else(|| DevToolsError::Snapshot("snapshot payload truncated".to_owned()))?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| DevToolsError::Snapshot("snapshot payload out of bounds".to_owned()))?;
        self.pos = end;
        Ok(slice)
    }

    fn take_array<const N: usize>(&mut self) -> Result<[u8; N], DevToolsError> {
        let slice = self.take(N)?;
        <[u8; N]>::try_from(slice)
            .map_err(|_| DevToolsError::Snapshot("unexpected slice width".to_owned()))
    }

    fn read_u16(&mut self) -> Result<u16, DevToolsError> {
        Ok(u16::from_le_bytes(self.take_array::<2>()?))
    }

    fn read_u32(&mut self) -> Result<u32, DevToolsError> {
        Ok(u32::from_le_bytes(self.take_array::<4>()?))
    }

    fn read_f64(&mut self) -> Result<f64, DevToolsError> {
        let value = f64::from_le_bytes(self.take_array::<8>()?);
        if !value.is_finite() || value < 0.0 {
            return Err(DevToolsError::Snapshot(
                "non-finite or negative floating point value in snapshot".to_owned(),
            ));
        }
        Ok(value)
    }

    fn read_bounded_len(&mut self, min_record_bytes: usize) -> Result<usize, DevToolsError> {
        let count = u32_to_usize(self.read_u32()?, "snapshot_count")?;
        let remaining = self.bytes.len().saturating_sub(self.pos);
        if count.saturating_mul(min_record_bytes) > remaining {
            return Err(DevToolsError::Snapshot(
                "declared snapshot record count exceeds remaining payload bytes".to_owned(),
            ));
        }
        Ok(count)
    }

    fn read_text(&mut self) -> Result<&'bytes str, DevToolsError> {
        let len = usize::from(self.read_u16()?);
        std::str::from_utf8(self.take(len)?)
            .map_err(|_| DevToolsError::Snapshot("snapshot word is not valid UTF-8".to_owned()))
    }

    fn read_word_id(&mut self, map: &[u32]) -> Result<u32, DevToolsError> {
        let idx = u32_to_usize(self.read_u32()?, "snapshot_word_index")?;
        map.get(idx)
            .copied()
            .ok_or_else(|| DevToolsError::Snapshot("snapshot word index out of range".to_owned()))
    }
}

/// Serialize `model`'s learned state to a gzip-compressed, SHA-256-verified snapshot.
pub fn encode(model: &NgramModel) -> Result<Vec<u8>, DevToolsError> {
    let vocab_len = model.vocab.len();
    let mut keep = vec![false; vocab_len];
    for (idx, kept) in keep.iter_mut().enumerate() {
        let cnt = model.count.get(idx).copied().unwrap_or(0.0);
        let raw_cnt = model.raw.get(idx).copied().unwrap_or(0);
        let slot = model.ctx_slot.get(idx).copied().unwrap_or(NONE);
        *kept = cnt > 0.0 || raw_cnt > 0 || slot != NONE;
    }
    for list in &model.followers {
        for &id in &list.ids {
            if let Ok(idx) = usize::try_from(id) {
                if let Some(slot) = keep.get_mut(idx) {
                    *slot = true;
                }
            }
        }
    }
    let mut pair_keys = vec![0u64; model.pair_total.len()];
    for (key, pair_id) in model.pairs.iter() {
        if let Ok(pair_idx) = usize::try_from(pair_id) {
            if let Some(slot) = pair_keys.get_mut(pair_idx) {
                *slot = key;
            }
        }
        for id_u64 in [key >> 32, key & 0xffff_ffff] {
            if let Ok(idx) = usize::try_from(id_u64) {
                if let Some(slot) = keep.get_mut(idx) {
                    *slot = true;
                }
            }
        }
    }
    for (key, _) in model.tri.iter() {
        if let Ok(idx) = usize::try_from(key & 0xffff_ffff) {
            if let Some(slot) = keep.get_mut(idx) {
                *slot = true;
            }
        }
    }
    for &id in model.tails.keys() {
        if let Ok(idx) = usize::try_from(id) {
            if let Some(slot) = keep.get_mut(idx) {
                *slot = true;
            }
        }
    }
    for prompt in &model.session.prompts {
        for &id in prompt {
            if let Ok(idx) = usize::try_from(id) {
                if let Some(slot) = keep.get_mut(idx) {
                    *slot = true;
                }
            }
        }
    }

    let mut index = vec![NONE; vocab_len];
    let mut writer = PayloadWriter::new();
    writer.put_f64(model.total);
    let kept_count = keep.iter().filter(|&&kept| kept).count();
    writer.put_len(kept_count)?;

    let mut next_idx = 0u32;
    for (idx, &kept) in keep.iter().enumerate() {
        if !kept {
            continue;
        }
        if let Some(slot) = index.get_mut(idx) {
            *slot = next_idx;
        }
        next_idx = next_idx.saturating_add(1);
        let id_u32 = usize_to_u32(idx, "snapshot_word_id")?;
        writer.put_text(model.vocab.word(id_u32));
        writer.put_f64(model.count.get(idx).copied().unwrap_or(0.0));
        writer.put_u32(model.raw.get(idx).copied().unwrap_or(0));
    }

    let contexts: Vec<(usize, &Followers)> = (0..vocab_len)
        .filter_map(|idx| {
            let slot = model.ctx_slot.get(idx).copied().unwrap_or(NONE);
            if slot == NONE {
                return None;
            }
            let slot_idx = usize::try_from(slot).ok()?;
            Some((idx, model.followers.get(slot_idx)?))
        })
        .collect();
    writer.put_len(contexts.len())?;
    for (idx, list) in contexts {
        writer.put_u32(index.get(idx).copied().unwrap_or(NONE));
        writer.put_len(list.ids.len())?;
        for (&fol_id, &cnt) in list.ids.iter().zip(&list.counts) {
            let fol_idx = u32_to_usize(fol_id, "snapshot_follower_id")?;
            writer.put_u32(index.get(fol_idx).copied().unwrap_or(NONE));
            writer.put_f64(cnt);
        }
    }

    writer.put_len(pair_keys.len())?;
    for (pair_idx, &key) in pair_keys.iter().enumerate() {
        let u_idx = usize::try_from(key >> 32).unwrap_or(0);
        let v_idx = usize::try_from(key & 0xffff_ffff).unwrap_or(0);
        writer.put_u32(index.get(u_idx).copied().unwrap_or(NONE));
        writer.put_u32(index.get(v_idx).copied().unwrap_or(NONE));
        writer.put_f64(model.pair_total.get(pair_idx).copied().unwrap_or(0.0));
        writer.put_u32(model.pair_types.get(pair_idx).copied().unwrap_or(0));
    }

    writer.put_len(model.tri.len())?;
    for (key, cnt) in model.tri.iter() {
        let pair_u32 = u32::try_from(key >> 32).unwrap_or(0);
        let w_idx = usize::try_from(key & 0xffff_ffff).unwrap_or(0);
        writer.put_u32(pair_u32);
        writer.put_u32(index.get(w_idx).copied().unwrap_or(NONE));
        writer.put_f64(cnt);
    }

    writer.put_len(model.tails.len())?;
    for (&id, forms) in &model.tails {
        let idx = u32_to_usize(id, "snapshot_tail_id")?;
        writer.put_u32(index.get(idx).copied().unwrap_or(NONE));
        writer.put_len(forms.len())?;
        for (form, cnt) in forms {
            writer.put_text(form);
            writer.put_f64(*cnt);
        }
    }

    writer.put_len(model.session.prompts.len())?;
    for prompt in &model.session.prompts {
        writer.put_len(prompt.len())?;
        for &id in prompt {
            let idx = u32_to_usize(id, "snapshot_session_id")?;
            writer.put_u32(index.get(idx).copied().unwrap_or(NONE));
        }
    }

    let digest = Sha256::digest(&writer.buf);
    let mut out = Vec::with_capacity(HEADER_LEN.saturating_add(writer.buf.len() / 2));
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&SNAPSHOT_VERSION.to_le_bytes());
    out.extend_from_slice(&digest);

    let mut encoder = GzEncoder::new(out, Compression::fast());
    encoder
        .write_all(&writer.buf)
        .map_err(|source| DevToolsError::Io {
            context: "ngram_snapshot.gzip_write",
            source,
        })?;
    encoder.finish().map_err(|source| DevToolsError::Io {
        context: "ngram_snapshot.gzip_finish",
        source,
    })
}

/// Restore an [`NgramModel`] from snapshot bytes, enforcing header, SHA-256, and size caps.
pub fn decode(
    bytes: &[u8],
    params: NgramParams,
    web: Arc<WebPrior>,
) -> Result<NgramModel, DevToolsError> {
    if bytes.len() > MAX_SNAPSHOT_COMPRESSED_BYTES {
        return Err(DevToolsError::BudgetExceeded {
            resource: "ngram_snapshot_compressed_bytes",
            observed: usize_to_u64_sat(bytes.len()),
            max: usize_to_u64_sat(MAX_SNAPSHOT_COMPRESSED_BYTES),
        });
    }
    if bytes.len() < HEADER_LEN || bytes.get(..8) != Some(MAGIC.as_slice()) {
        return Err(DevToolsError::Snapshot(
            "missing or invalid n-gram snapshot magic".to_owned(),
        ));
    }
    let version_bytes = bytes
        .get(8..12)
        .and_then(|slice| <[u8; 4]>::try_from(slice).ok())
        .ok_or_else(|| DevToolsError::Snapshot("truncated snapshot header".to_owned()))?;
    let version = u32::from_le_bytes(version_bytes);
    if version != SNAPSHOT_VERSION {
        return Err(DevToolsError::Snapshot(format!(
            "unsupported n-gram snapshot version {version} (expected {SNAPSHOT_VERSION})"
        )));
    }
    let expected_digest = bytes
        .get(12..HEADER_LEN)
        .ok_or_else(|| DevToolsError::Snapshot("truncated snapshot digest".to_owned()))?;
    let compressed = bytes
        .get(HEADER_LEN..)
        .ok_or_else(|| DevToolsError::Snapshot("missing compressed snapshot payload".to_owned()))?;

    let mut decoder = GzDecoder::new(compressed)
        .take(usize_to_u64_sat(MAX_SNAPSHOT_DECOMPRESSED_BYTES).saturating_add(1));
    let mut payload = Vec::new();
    decoder.read_to_end(&mut payload).map_err(|_| {
        DevToolsError::Snapshot("corrupt gzip stream in n-gram snapshot".to_owned())
    })?;
    if payload.len() > MAX_SNAPSHOT_DECOMPRESSED_BYTES {
        return Err(DevToolsError::BudgetExceeded {
            resource: "ngram_snapshot_decompressed_bytes",
            observed: usize_to_u64_sat(payload.len()),
            max: usize_to_u64_sat(MAX_SNAPSHOT_DECOMPRESSED_BYTES),
        });
    }
    let actual_digest = Sha256::digest(&payload);
    if actual_digest.as_slice() != expected_digest {
        return Err(DevToolsError::Snapshot(
            "n-gram snapshot SHA-256 integrity check failed".to_owned(),
        ));
    }

    let mut reader = PayloadReader {
        bytes: &payload,
        pos: 0,
    };
    let total = reader.read_f64()?;
    let word_count = reader.read_bounded_len(14)?;
    let mut words = Vec::with_capacity(word_count);
    for _ in 0..word_count {
        words.push((reader.read_text()?, reader.read_f64()?, reader.read_u32()?));
    }
    let extra_words: Vec<&str> = words.iter().map(|&(word, ..)| word).collect();
    let mut model = NgramModel::with_words(params, web, extra_words);
    model.total = total;

    let mut map = Vec::with_capacity(word_count);
    for &(word, cnt, raw_cnt) in &words {
        let id = model.vocab.find(word).ok_or_else(|| {
            DevToolsError::Snapshot("snapshot word missing from rebuilt vocabulary".to_owned())
        })?;
        let idx = u32_to_usize(id, "snapshot_vocab_id")?;
        if let Some(slot) = model.count.get_mut(idx) {
            *slot = cnt;
        }
        if let Some(slot) = model.raw.get_mut(idx) {
            *slot = raw_cnt;
        }
        map.push(id);
    }

    let mut order = Vec::new();
    let ctx_count = reader.read_bounded_len(8)?;
    for _ in 0..ctx_count {
        let ctx_id = reader.read_word_id(&map)?;
        let fol_count = reader.read_bounded_len(12)?;
        order.clear();
        for _ in 0..fol_count {
            order.push((reader.read_word_id(&map)?, reader.read_f64()?));
        }
        order.sort_unstable_by_key(|&(id, _)| id);
        let mut list = Followers::default();
        for &(id, cnt) in &order {
            if list.ids.last() == Some(&id) {
                return Err(DevToolsError::Snapshot(
                    "duplicate follower in n-gram snapshot".to_owned(),
                ));
            }
            list.total += cnt;
            list.ids.push(id);
            list.counts.push(cnt);
        }
        let ctx_idx = u32_to_usize(ctx_id, "snapshot_ctx_id")?;
        if model.ctx_slot.get(ctx_idx).copied().unwrap_or(NONE) != NONE {
            return Err(DevToolsError::Snapshot(
                "duplicate context in n-gram snapshot".to_owned(),
            ));
        }
        let next_slot = usize_to_u32(model.followers.len(), "snapshot_ctx_slot")?;
        if let Some(slot) = model.ctx_slot.get_mut(ctx_idx) {
            *slot = next_slot;
        }
        model.followers.push(list);
    }

    let pair_count = reader.read_bounded_len(20)?;
    for pair_idx in 0..pair_count {
        let ctx_u = reader.read_word_id(&map)?;
        let ctx_v = reader.read_word_id(&map)?;
        let pair_u32 = usize_to_u32(pair_idx, "snapshot_pair_idx")?;
        let pair_key = (u64::from(ctx_u) << 32) | u64::from(ctx_v);
        let (_, fresh) = model.pairs.update(pair_key, |slot| *slot = pair_u32);
        if !fresh {
            return Err(DevToolsError::Snapshot(
                "duplicate trigram context pair in snapshot".to_owned(),
            ));
        }
        model.pair_total.push(reader.read_f64()?);
        model.pair_types.push(reader.read_u32()?);
    }

    let tri_count = reader.read_bounded_len(16)?;
    for _ in 0..tri_count {
        let pair_id = reader.read_u32()?;
        if u32_to_usize(pair_id, "snapshot_tri_pair")? >= pair_count {
            return Err(DevToolsError::Snapshot(
                "trigram pair index out of range".to_owned(),
            ));
        }
        let word_id = reader.read_word_id(&map)?;
        let cnt = reader.read_f64()?;
        let tri_key = (u64::from(pair_id) << 32) | u64::from(word_id);
        model.tri.update(tri_key, |slot| *slot = cnt);
    }

    let tail_count = reader.read_bounded_len(8)?;
    for _ in 0..tail_count {
        let word_id = reader.read_word_id(&map)?;
        let form_count = reader.read_bounded_len(10)?;
        let mut forms = Vec::with_capacity(form_count);
        for _ in 0..form_count {
            let form = reader.read_text()?;
            let cnt = reader.read_f64()?;
            forms.push((form.into(), cnt));
        }
        model.tails.insert(word_id, forms);
    }

    let prompt_count = reader.read_bounded_len(4)?;
    let mut prompts = Vec::with_capacity(prompt_count);
    for _ in 0..prompt_count {
        let len = reader.read_bounded_len(4)?;
        let mut prompt = Vec::with_capacity(len);
        for _ in 0..len {
            prompt.push(reader.read_word_id(&map)?);
        }
        prompts.push(prompt);
    }

    if reader.pos != payload.len() {
        return Err(DevToolsError::Snapshot(
            "unexpected trailing bytes in n-gram snapshot".to_owned(),
        ));
    }

    model.restore_session(prompts);
    model.rebuild_ranges();
    model.sweep_hygiene();
    Ok(model)
}

/// Write `bytes` atomically to `state_dir/filename` with owner-only (`0o600`) permissions.
///
/// Fails closed if `filename` is empty, absolute, or traverses directories.
pub fn persist_atomic(state_dir: &Path, filename: &str, bytes: &[u8]) -> Result<(), DevToolsError> {
    let validated = validate_single_snapshot_filename(filename)?;
    private::create_dir_all(state_dir).map_err(|source| DevToolsError::Io {
        context: "ngram_snapshot.create_dir",
        source,
    })?;
    private::replace_file(&state_dir.join(validated), bytes).map_err(|source| DevToolsError::Io {
        context: "ngram_snapshot.write_atomic",
        source,
    })
}

fn validate_single_snapshot_filename(filename: &str) -> Result<String, DevToolsError> {
    let parsed =
        RelativeResourcePath::parse(filename).map_err(|err| DevToolsError::InvalidEntryPath {
            path: filename.to_owned(),
            reason: err.to_string(),
        })?;
    if parsed.is_root() || parsed.as_str().contains('/') {
        return Err(DevToolsError::InvalidEntryPath {
            path: filename.to_owned(),
            reason: "snapshot filename must be a single relative path component".to_owned(),
        });
    }
    Ok(parsed.as_str().to_owned())
}

/// Read `state_dir/filename` bounded via [`ConfinedRoot`], returning `Ok(None)` if absent.
pub fn load_confined(state_dir: &Path, filename: &str) -> Result<Option<Vec<u8>>, DevToolsError> {
    let root = match ConfinedRoot::open(state_dir) {
        Ok(root) => root,
        Err(FsSafeError::NotFound { .. }) => return Ok(None),
        Err(FsSafeError::Io { source, .. }) if source.kind() == std::io::ErrorKind::NotFound => {
            return Ok(None);
        }
        Err(err) => return Err(DevToolsError::FsSafe(err)),
    };
    let read = match root.read_file_bounded(filename, MAX_SNAPSHOT_COMPRESSED_BYTES) {
        Ok(read) => read,
        Err(FsSafeError::NotFound { .. }) => return Ok(None),
        Err(FsSafeError::Io { source, .. }) if source.kind() == std::io::ErrorKind::NotFound => {
            return Ok(None);
        }
        Err(err) => return Err(DevToolsError::FsSafe(err)),
    };
    if read.truncated {
        return Err(DevToolsError::BudgetExceeded {
            resource: "ngram_snapshot_compressed_bytes",
            observed: read.total_size_bytes,
            max: usize_to_u64_sat(MAX_SNAPSHOT_COMPRESSED_BYTES),
        });
    }
    Ok(Some(read.bytes))
}
