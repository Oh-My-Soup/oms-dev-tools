//! Bounded, streaming pure-Rust gzip + SHA-256 verified binary snapshot codec for [`NgramModel`].
//!
//! Layout: `b"OMSNGM\0\0"`, `u32` version (little endian), 32-byte SHA-256 digest of the
//! uncompressed payload, followed by one pure-Rust gzip (`zlib-rs`) frame. Pre-allocation
//! limits (`CS-37`) bound both encoder and decoder uncompressed/compressed byte budgets and
//! every model table count before allocation.

use std::{collections::HashSet, io::Read, path::Path, sync::Arc};

use flate2::read::GzDecoder;
use oms_contracts::RelativeResourcePath;
use oms_platform_fs_safe::{ConfinedRoot, FsSafeError};
use oms_platform_user::private;
use sha2::{Digest, Sha256};

use crate::{
    error::DevToolsError,
    num::{u32_to_usize, usize_to_u32, usize_to_u64_sat},
    predict::{
        limits::budget_exceeded,
        model::{NONE, NgramModel},
        params::NgramParams,
        snapshot_codec::{BoundedSnapshotEncoder, PayloadReader},
        structures::Followers,
        text::BOS,
        web::WebPrior,
    },
};

pub(crate) const MAGIC: &[u8; 8] = b"OMSNGM\0\0";

/// Current snapshot binary format version.
pub const SNAPSHOT_VERSION: u32 = 1;

/// Header byte length (`magic[8] + version[4] + sha256[32]`).
pub(crate) const HEADER_LEN: usize = 44;

/// Hard cap on compressed snapshot bytes (16 MiB, `CS-37`).
pub const MAX_SNAPSHOT_COMPRESSED_BYTES: usize = 16 * 1024 * 1024;

/// Hard cap on decompressed snapshot payload bytes (64 MiB, `CS-37`).
pub const MAX_SNAPSHOT_DECOMPRESSED_BYTES: usize = 64 * 1024 * 1024;

/// Serialize `model`'s learned state to a gzip-compressed, SHA-256-verified snapshot using
/// strict streaming byte limits (`MAX_SNAPSHOT_DECOMPRESSED_BYTES` / `MAX_SNAPSHOT_COMPRESSED_BYTES`).
pub fn encode(model: &NgramModel) -> Result<Vec<u8>, DevToolsError> {
    encode_with_limits(
        model,
        MAX_SNAPSHOT_DECOMPRESSED_BYTES,
        MAX_SNAPSHOT_COMPRESSED_BYTES,
    )
}

/// Serialize `model`'s learned state with explicit uncompressed and compressed byte caps
/// (each clamped to hard `CS-37` maxima).
pub fn encode_with_limits(
    model: &NgramModel,
    max_decompressed_bytes: usize,
    max_compressed_bytes: usize,
) -> Result<Vec<u8>, DevToolsError> {
    model.params.validate()?;
    let limits = model.params.limits;
    if max_decompressed_bytes == 0 || max_decompressed_bytes > MAX_SNAPSHOT_DECOMPRESSED_BYTES {
        return Err(DevToolsError::InvalidConfig {
            field: "max_decompressed_bytes",
            reason: format!("must be in 1..={MAX_SNAPSHOT_DECOMPRESSED_BYTES}"),
        });
    }
    if max_compressed_bytes == 0 || max_compressed_bytes > MAX_SNAPSHOT_COMPRESSED_BYTES {
        return Err(DevToolsError::InvalidConfig {
            field: "max_compressed_bytes",
            reason: format!("must be in 1..={MAX_SNAPSHOT_COMPRESSED_BYTES}"),
        });
    }
    let heap = model.heap_bytes();
    if heap > limits.max_heap_bytes {
        return Err(budget_exceeded(
            "ngram_heap_bytes",
            heap,
            limits.max_heap_bytes,
        ));
    }
    if model.pair_total.len() != model.pair_types.len() {
        return Err(DevToolsError::Snapshot(
            "inconsistent trigram pair metadata tables".to_owned(),
        ));
    }
    if model.pair_total.len() > limits.max_trigram_pairs {
        return Err(budget_exceeded(
            "ngram_trigram_pairs",
            model.pair_total.len(),
            limits.max_trigram_pairs,
        ));
    }
    if model.tri.len() > limits.max_trigrams {
        return Err(budget_exceeded(
            "ngram_trigrams",
            model.tri.len(),
            limits.max_trigrams,
        ));
    }
    if model.tails.len() > limits.max_tail_words {
        return Err(budget_exceeded(
            "ngram_tail_words",
            model.tails.len(),
            limits.max_tail_words,
        ));
    }
    if model.session.prompts.len() > model.params.session_prompts {
        return Err(budget_exceeded(
            "ngram_session_prompts",
            model.session.prompts.len(),
            model.params.session_prompts,
        ));
    }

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
    let mut pair_seen = vec![false; model.pair_total.len()];
    for (key, pair_id) in model.pairs.iter() {
        let pair_idx = u32_to_usize(pair_id, "snapshot_pair_id")?;
        if pair_idx >= pair_keys.len() {
            return Err(DevToolsError::Snapshot(
                "pair index out of range during encode".to_owned(),
            ));
        }
        if let Some(slot) = pair_keys.get_mut(pair_idx) {
            *slot = key;
        }
        if let Some(flag) = pair_seen.get_mut(pair_idx) {
            *flag = true;
        }
        for id_u64 in [key >> 32, key & 0xffff_ffff] {
            if let Ok(idx) = usize::try_from(id_u64) {
                if let Some(slot) = keep.get_mut(idx) {
                    *slot = true;
                }
            }
        }
    }
    if pair_seen.iter().any(|&seen| !seen) {
        return Err(DevToolsError::Snapshot(
            "unreferenced trigram pair slot during encode".to_owned(),
        ));
    }
    for (key, _) in model.tri.iter() {
        let pair_idx = u32_to_usize(u32::try_from(key >> 32).unwrap_or(u32::MAX), "tri_pair")?;
        if pair_idx >= pair_keys.len() {
            return Err(DevToolsError::Snapshot(
                "trigram pair index out of range during encode".to_owned(),
            ));
        }
        if let Ok(idx) = usize::try_from(key & 0xffff_ffff) {
            if let Some(slot) = keep.get_mut(idx) {
                *slot = true;
            }
        }
    }
    for (&id, forms) in &model.tails {
        if forms.len() > limits.max_tails_per_word {
            return Err(budget_exceeded(
                "ngram_tails_per_word",
                forms.len(),
                limits.max_tails_per_word,
            ));
        }
        if let Ok(idx) = usize::try_from(id) {
            if let Some(slot) = keep.get_mut(idx) {
                *slot = true;
            }
        }
    }
    for prompt in &model.session.prompts {
        if prompt.len() > limits.max_prompt_words {
            return Err(budget_exceeded(
                "ngram_prompt_words",
                prompt.len(),
                limits.max_prompt_words,
            ));
        }
        for &id in prompt {
            if let Ok(idx) = usize::try_from(id) {
                if let Some(slot) = keep.get_mut(idx) {
                    *slot = true;
                }
            }
        }
    }

    let mut kept_learned = 0usize;
    for (idx, &kept) in keep.iter().enumerate() {
        if !kept {
            continue;
        }
        let id_u32 = usize_to_u32(idx, "snapshot_word_id")?;
        let word = model.vocab.word(id_u32);
        if word != BOS && model.web.words.find(word).is_none() {
            kept_learned = kept_learned.saturating_add(1);
        }
    }
    if kept_learned > limits.max_vocab_words {
        return Err(budget_exceeded(
            "ngram_vocab_words",
            kept_learned,
            limits.max_vocab_words,
        ));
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
    let total_bigrams: usize = contexts
        .iter()
        .fold(0usize, |acc, (_, list)| acc.saturating_add(list.ids.len()));
    if total_bigrams > limits.max_bigrams {
        return Err(budget_exceeded(
            "ngram_bigrams",
            total_bigrams,
            limits.max_bigrams,
        ));
    }

    let mut index = vec![NONE; vocab_len];
    let mut writer = BoundedSnapshotEncoder::new(
        max_decompressed_bytes,
        max_compressed_bytes,
        limits.max_word_bytes,
    )?;
    writer.put_f64(model.total)?;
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
        writer.put_text(model.vocab.word(id_u32))?;
        writer.put_f64(model.count.get(idx).copied().unwrap_or(0.0))?;
        writer.put_u32(model.raw.get(idx).copied().unwrap_or(0))?;
    }

    writer.put_len(contexts.len())?;
    for (idx, list) in contexts {
        writer.put_u32(mapped_index(&index, idx)?)?;
        writer.put_len(list.ids.len())?;
        for (&fol_id, &cnt) in list.ids.iter().zip(&list.counts) {
            let fol_idx = u32_to_usize(fol_id, "snapshot_follower_id")?;
            writer.put_u32(mapped_index(&index, fol_idx)?)?;
            writer.put_f64(cnt)?;
        }
    }

    writer.put_len(pair_keys.len())?;
    for (pair_idx, &key) in pair_keys.iter().enumerate() {
        let u_idx = usize::try_from(key >> 32).unwrap_or(usize::MAX);
        let v_idx = usize::try_from(key & 0xffff_ffff).unwrap_or(usize::MAX);
        writer.put_u32(mapped_index(&index, u_idx)?)?;
        writer.put_u32(mapped_index(&index, v_idx)?)?;
        writer.put_f64(model.pair_total.get(pair_idx).copied().unwrap_or(0.0))?;
        writer.put_u32(model.pair_types.get(pair_idx).copied().unwrap_or(0))?;
    }

    writer.put_len(model.tri.len())?;
    for (key, cnt) in model.tri.iter() {
        let pair_u32 = u32::try_from(key >> 32).unwrap_or(u32::MAX);
        let w_idx = usize::try_from(key & 0xffff_ffff).unwrap_or(usize::MAX);
        writer.put_u32(pair_u32)?;
        writer.put_u32(mapped_index(&index, w_idx)?)?;
        writer.put_f64(cnt)?;
    }

    writer.put_len(model.tails.len())?;
    for (&id, forms) in &model.tails {
        let idx = u32_to_usize(id, "snapshot_tail_id")?;
        writer.put_u32(mapped_index(&index, idx)?)?;
        writer.put_len(forms.len())?;
        for (form, cnt) in forms {
            writer.put_text(form)?;
            writer.put_f64(*cnt)?;
        }
    }

    writer.put_len(model.session.prompts.len())?;
    for prompt in &model.session.prompts {
        writer.put_len(prompt.len())?;
        for &id in prompt {
            let idx = u32_to_usize(id, "snapshot_session_id")?;
            writer.put_u32(mapped_index(&index, idx)?)?;
        }
    }

    writer.finish()
}

fn mapped_index(index: &[u32], idx: usize) -> Result<u32, DevToolsError> {
    let mapped = index.get(idx).copied().unwrap_or(NONE);
    if mapped == NONE {
        return Err(DevToolsError::Snapshot(
            "unmapped word reference during snapshot encode".to_owned(),
        ));
    }
    Ok(mapped)
}

/// Restore an [`NgramModel`] from snapshot bytes, enforcing header, SHA-256, byte caps,
/// and all `params.limits` maxima before allocation (`CS-37`).
pub fn decode(
    bytes: &[u8],
    params: NgramParams,
    web: Arc<WebPrior>,
) -> Result<NgramModel, DevToolsError> {
    params.validate()?;
    let limits = params.limits;
    if bytes.len() > MAX_SNAPSHOT_COMPRESSED_BYTES {
        return Err(budget_exceeded(
            "ngram_snapshot_compressed_bytes",
            bytes.len(),
            MAX_SNAPSHOT_COMPRESSED_BYTES,
        ));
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
        return Err(budget_exceeded(
            "ngram_snapshot_decompressed_bytes",
            payload.len(),
            MAX_SNAPSHOT_DECOMPRESSED_BYTES,
        ));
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
    let max_snapshot_words = limits
        .max_vocab_words
        .saturating_add(web.len())
        .saturating_add(1);
    if word_count > max_snapshot_words {
        return Err(budget_exceeded(
            "ngram_vocab_words",
            word_count,
            max_snapshot_words,
        ));
    }
    let mut words = Vec::with_capacity(word_count);
    let mut seen_words = HashSet::with_capacity(word_count);
    let mut learned_extra_count = 0usize;
    for _ in 0..word_count {
        let word = reader.read_text()?;
        if word.is_empty() {
            return Err(DevToolsError::Snapshot(
                "empty word entry in n-gram snapshot".to_owned(),
            ));
        }
        if word != BOS && word.len() > limits.max_word_bytes {
            return Err(budget_exceeded(
                "ngram_word_bytes",
                word.len(),
                limits.max_word_bytes,
            ));
        }
        if !seen_words.insert(word) {
            return Err(DevToolsError::Snapshot(
                "duplicate word entry in n-gram snapshot".to_owned(),
            ));
        }
        if word != BOS && web.words.find(word).is_none() {
            learned_extra_count = learned_extra_count.saturating_add(1);
            if learned_extra_count > limits.max_vocab_words {
                return Err(budget_exceeded(
                    "ngram_vocab_words",
                    learned_extra_count,
                    limits.max_vocab_words,
                ));
            }
        }
        words.push((word, reader.read_f64()?, reader.read_u32()?));
    }

    let extra_words: Vec<&str> = words.iter().map(|&(word, ..)| word).collect();
    let mut model = NgramModel::try_with_words(params, web, extra_words)?;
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
    if ctx_count > model.vocab.len() {
        return Err(budget_exceeded(
            "ngram_bigrams",
            ctx_count,
            model.vocab.len(),
        ));
    }
    let mut total_bigrams = 0usize;
    for _ in 0..ctx_count {
        let ctx_id = reader.read_word_id(&map)?;
        let fol_count = reader.read_bounded_len(12)?;
        total_bigrams = total_bigrams.saturating_add(fol_count);
        if total_bigrams > limits.max_bigrams {
            return Err(budget_exceeded(
                "ngram_bigrams",
                total_bigrams,
                limits.max_bigrams,
            ));
        }
        check_projected_model_heap(
            &model,
            fol_count
                .saturating_mul(12)
                .saturating_add(size_of::<Followers>()),
        )?;
        order.clear();
        order.reserve(fol_count);
        for _ in 0..fol_count {
            order.push((reader.read_word_id(&map)?, reader.read_f64()?));
        }
        order.sort_unstable_by_key(|&(id, _)| id);
        let mut list = Followers::default();
        list.ids.reserve(fol_count);
        list.counts.reserve(fol_count);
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
        check_model_heap(&model)?;
    }
    model.bigram_count = total_bigrams;

    let pair_count = reader.read_bounded_len(20)?;
    if pair_count > limits.max_trigram_pairs {
        return Err(budget_exceeded(
            "ngram_trigram_pairs",
            pair_count,
            limits.max_trigram_pairs,
        ));
    }
    check_projected_model_heap(&model, pair_count.saturating_mul(24))?;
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
    check_model_heap(&model)?;

    let tri_count = reader.read_bounded_len(16)?;
    if tri_count > limits.max_trigrams {
        return Err(budget_exceeded(
            "ngram_trigrams",
            tri_count,
            limits.max_trigrams,
        ));
    }
    check_projected_model_heap(&model, tri_count.saturating_mul(16))?;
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
        let (_, fresh) = model.tri.update(tri_key, |slot| *slot = cnt);
        if !fresh {
            return Err(DevToolsError::Snapshot(
                "duplicate trigram entry in n-gram snapshot".to_owned(),
            ));
        }
    }
    check_model_heap(&model)?;

    let tail_count = reader.read_bounded_len(8)?;
    if tail_count > limits.max_tail_words {
        return Err(budget_exceeded(
            "ngram_tail_words",
            tail_count,
            limits.max_tail_words,
        ));
    }
    for _ in 0..tail_count {
        let word_id = reader.read_word_id(&map)?;
        if model.tails.contains_key(&word_id) {
            return Err(DevToolsError::Snapshot(
                "duplicate case-tail word in n-gram snapshot".to_owned(),
            ));
        }
        let form_count = reader.read_bounded_len(10)?;
        if form_count > limits.max_tails_per_word {
            return Err(budget_exceeded(
                "ngram_tails_per_word",
                form_count,
                limits.max_tails_per_word,
            ));
        }
        check_projected_model_heap(&model, form_count.saturating_mul(24).saturating_add(48))?;
        let mut forms = Vec::with_capacity(form_count);
        for _ in 0..form_count {
            let form = reader.read_text()?;
            if form.is_empty() {
                return Err(DevToolsError::Snapshot(
                    "empty case-tail form in n-gram snapshot".to_owned(),
                ));
            }
            if form.len() > limits.max_word_bytes {
                return Err(budget_exceeded(
                    "ngram_word_bytes",
                    form.len(),
                    limits.max_word_bytes,
                ));
            }
            let cnt = reader.read_f64()?;
            forms.push((form.into(), cnt));
        }
        model.tails.insert(word_id, forms);
        check_model_heap(&model)?;
    }

    let prompt_count = reader.read_bounded_len(4)?;
    if prompt_count > model.params.session_prompts {
        return Err(budget_exceeded(
            "ngram_session_prompts",
            prompt_count,
            model.params.session_prompts,
        ));
    }
    check_projected_model_heap(&model, prompt_count.saturating_mul(24))?;
    let mut prompts = Vec::with_capacity(prompt_count);
    let mut prompt_word_bytes = 0usize;
    for _ in 0..prompt_count {
        let len = reader.read_bounded_len(4)?;
        if len > limits.max_prompt_words {
            return Err(budget_exceeded(
                "ngram_prompt_words",
                len,
                limits.max_prompt_words,
            ));
        }
        prompt_word_bytes = prompt_word_bytes
            .saturating_add(len.saturating_mul(4))
            .saturating_add(24);
        check_projected_model_heap(&model, prompt_word_bytes)?;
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
    check_model_heap(&model)?;
    Ok(model)
}

fn check_model_heap(model: &NgramModel) -> Result<(), DevToolsError> {
    let heap = model.heap_bytes();
    let max_heap = model.params.limits.max_heap_bytes;
    if heap > max_heap {
        return Err(budget_exceeded("ngram_heap_bytes", heap, max_heap));
    }
    Ok(())
}

fn check_projected_model_heap(model: &NgramModel, add_bytes: usize) -> Result<(), DevToolsError> {
    let projected = model.heap_bytes().saturating_add(add_bytes);
    let max_heap = model.params.limits.max_heap_bytes;
    if projected > max_heap {
        return Err(budget_exceeded("ngram_heap_bytes", projected, max_heap));
    }
    Ok(())
}

/// Write `bytes` atomically to `state_dir/filename` with owner-only (`0o600`) permissions.
///
/// Fails closed if `filename` is empty, absolute, traverses directories, or `bytes` exceeds
/// [`MAX_SNAPSHOT_COMPRESSED_BYTES`].
pub fn persist_atomic(state_dir: &Path, filename: &str, bytes: &[u8]) -> Result<(), DevToolsError> {
    let validated = validate_single_snapshot_filename(filename)?;
    if bytes.len() > MAX_SNAPSHOT_COMPRESSED_BYTES {
        return Err(budget_exceeded(
            "ngram_snapshot_compressed_bytes",
            bytes.len(),
            MAX_SNAPSHOT_COMPRESSED_BYTES,
        ));
    }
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
