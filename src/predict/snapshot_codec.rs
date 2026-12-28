//! Streaming bounded gzip + SHA-256 writer and payload reader for [`crate::predict::snapshot`].

use std::io::Write;

use flate2::{Compression, write::GzEncoder};
use sha2::{Digest, Sha256};

use crate::{
    error::DevToolsError,
    num::{u32_to_usize, usize_to_u32},
    predict::{
        limits::budget_exceeded,
        snapshot::{HEADER_LEN, MAGIC, SNAPSHOT_VERSION},
        text::BOS,
    },
};

struct BoundedVecWriter {
    buf: Vec<u8>,
    max_len: usize,
    observed: usize,
    exceeded: bool,
}

impl BoundedVecWriter {
    fn with_header(max_len: usize) -> Result<Self, DevToolsError> {
        if max_len < HEADER_LEN {
            return Err(budget_exceeded(
                "ngram_snapshot_compressed_bytes",
                HEADER_LEN,
                max_len,
            ));
        }
        let mut buf = Vec::with_capacity(max_len.clamp(HEADER_LEN, 4_096));
        buf.extend_from_slice(MAGIC);
        buf.extend_from_slice(&SNAPSHOT_VERSION.to_le_bytes());
        buf.extend_from_slice(&[0u8; 32]);
        Ok(Self {
            buf,
            max_len,
            observed: HEADER_LEN,
            exceeded: false,
        })
    }
}

impl Write for BoundedVecWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let next = self.buf.len().saturating_add(buf.len());
        if next > self.max_len {
            self.observed = next;
            self.exceeded = true;
            return Err(std::io::Error::new(
                std::io::ErrorKind::WriteZero,
                "compressed snapshot byte budget exceeded",
            ));
        }
        self.buf.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Streaming gzip + SHA-256 encoder enforcing uncompressed and compressed byte ceilings
/// before every write with zero uncompressed buffer allocation.
pub(crate) struct BoundedSnapshotEncoder {
    gz: GzEncoder<BoundedVecWriter>,
    hasher: Sha256,
    uncompressed_bytes: usize,
    max_decompressed_bytes: usize,
    max_word_bytes: usize,
}

impl BoundedSnapshotEncoder {
    pub(crate) fn new(
        max_decompressed_bytes: usize,
        max_compressed_bytes: usize,
        max_word_bytes: usize,
    ) -> Result<Self, DevToolsError> {
        let inner = BoundedVecWriter::with_header(max_compressed_bytes)?;
        Ok(Self {
            gz: GzEncoder::new(inner, Compression::fast()),
            hasher: Sha256::new(),
            uncompressed_bytes: 0,
            max_decompressed_bytes,
            max_word_bytes,
        })
    }

    fn write_bytes(&mut self, data: &[u8]) -> Result<(), DevToolsError> {
        let next = self.uncompressed_bytes.saturating_add(data.len());
        if next > self.max_decompressed_bytes {
            return Err(budget_exceeded(
                "ngram_snapshot_decompressed_bytes",
                next,
                self.max_decompressed_bytes,
            ));
        }
        self.uncompressed_bytes = next;
        self.hasher.update(data);
        if let Err(source) = self.gz.write_all(data) {
            let inner = self.gz.get_ref();
            if inner.exceeded {
                return Err(budget_exceeded(
                    "ngram_snapshot_compressed_bytes",
                    inner.observed,
                    inner.max_len,
                ));
            }
            return Err(DevToolsError::Io {
                context: "ngram_snapshot.gzip_write",
                source,
            });
        }
        Ok(())
    }

    pub(crate) fn put_u16(&mut self, value: u16) -> Result<(), DevToolsError> {
        self.write_bytes(&value.to_le_bytes())
    }

    pub(crate) fn put_u32(&mut self, value: u32) -> Result<(), DevToolsError> {
        self.write_bytes(&value.to_le_bytes())
    }

    pub(crate) fn put_len(&mut self, value: usize) -> Result<(), DevToolsError> {
        let len_u32 = usize_to_u32(value, "snapshot_len")?;
        self.put_u32(len_u32)
    }

    pub(crate) fn put_f64(&mut self, value: f64) -> Result<(), DevToolsError> {
        if !value.is_finite() || value < 0.0 {
            return Err(DevToolsError::Snapshot(
                "cannot encode non-finite or negative floating point value".to_owned(),
            ));
        }
        self.write_bytes(&value.to_le_bytes())
    }

    pub(crate) fn put_text(&mut self, text: &str) -> Result<(), DevToolsError> {
        if text.is_empty() {
            return Err(DevToolsError::Snapshot(
                "cannot encode empty vocabulary word".to_owned(),
            ));
        }
        if text != BOS && text.len() > self.max_word_bytes {
            return Err(budget_exceeded(
                "ngram_word_bytes",
                text.len(),
                self.max_word_bytes,
            ));
        }
        let len_u16 = u16::try_from(text.len())
            .map_err(|_| budget_exceeded("ngram_word_bytes", text.len(), usize::from(u16::MAX)))?;
        self.put_u16(len_u16)?;
        self.write_bytes(text.as_bytes())
    }

    pub(crate) fn finish(mut self) -> Result<Vec<u8>, DevToolsError> {
        if let Err(source) = self.gz.try_finish() {
            let inner = self.gz.get_ref();
            if inner.exceeded {
                return Err(budget_exceeded(
                    "ngram_snapshot_compressed_bytes",
                    inner.observed,
                    inner.max_len,
                ));
            }
            return Err(DevToolsError::Io {
                context: "ngram_snapshot.gzip_finish",
                source,
            });
        }
        let mut inner = self.gz.finish().map_err(|source| DevToolsError::Io {
            context: "ngram_snapshot.gzip_finish",
            source,
        })?;
        if inner.buf.len() > inner.max_len {
            return Err(budget_exceeded(
                "ngram_snapshot_compressed_bytes",
                inner.buf.len(),
                inner.max_len,
            ));
        }
        let digest = self.hasher.finalize();
        if let Some(slot) = inner.buf.get_mut(12..HEADER_LEN) {
            slot.copy_from_slice(&digest);
        }
        Ok(inner.buf)
    }
}

pub(crate) struct PayloadReader<'bytes> {
    pub(crate) bytes: &'bytes [u8],
    pub(crate) pos: usize,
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

    pub(crate) fn read_u16(&mut self) -> Result<u16, DevToolsError> {
        Ok(u16::from_le_bytes(self.take_array::<2>()?))
    }

    pub(crate) fn read_u32(&mut self) -> Result<u32, DevToolsError> {
        Ok(u32::from_le_bytes(self.take_array::<4>()?))
    }

    pub(crate) fn read_f64(&mut self) -> Result<f64, DevToolsError> {
        let value = f64::from_le_bytes(self.take_array::<8>()?);
        if !value.is_finite() || value < 0.0 {
            return Err(DevToolsError::Snapshot(
                "non-finite or negative floating point value in snapshot".to_owned(),
            ));
        }
        Ok(value)
    }

    pub(crate) fn read_bounded_len(
        &mut self,
        min_record_bytes: usize,
    ) -> Result<usize, DevToolsError> {
        let count = u32_to_usize(self.read_u32()?, "snapshot_count")?;
        let remaining = self.bytes.len().saturating_sub(self.pos);
        if count.saturating_mul(min_record_bytes) > remaining {
            return Err(DevToolsError::Snapshot(
                "declared snapshot record count exceeds remaining payload bytes".to_owned(),
            ));
        }
        Ok(count)
    }

    pub(crate) fn read_text(&mut self) -> Result<&'bytes str, DevToolsError> {
        let len = usize::from(self.read_u16()?);
        std::str::from_utf8(self.take(len)?)
            .map_err(|_| DevToolsError::Snapshot("snapshot word is not valid UTF-8".to_owned()))
    }

    pub(crate) fn read_word_id(&mut self, map: &[u32]) -> Result<u32, DevToolsError> {
        let idx = u32_to_usize(self.read_u32()?, "snapshot_word_index")?;
        map.get(idx)
            .copied()
            .ok_or_else(|| DevToolsError::Snapshot("snapshot word index out of range".to_owned()))
    }
}
