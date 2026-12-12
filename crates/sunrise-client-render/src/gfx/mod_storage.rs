//! Retained GPU storage buffers backing [`mod_api::StorageBufferRef`] (vanilla's `GpuBuffer`).
//!
//! A buffer is capped at the device's `max_buffer_size`; a binding takes a range
//! ([`mod_api::StorageBufferSlice`], vanilla's `GpuBufferSlice`) of at most
//! `max_storage_buffer_binding_size` bytes whose offset is a multiple of
//! `min_storage_buffer_offset_alignment`. Writes are queued by `write_range` and applied in call
//! order by [`ModStorageBuffers::flush`] before the frame, as region updates to dynamic textures
//! are. A buffer survives a same-device resource reload and a world close. It is freed on
//! release, mod unload or device replacement.

use mod_api::__private::game::Fields;
use mod_api::{BufferError, StorageBufferDescriptor, StorageBufferRef, StorageBufferSlice};
use std::collections::BTreeSet;

struct ModStorageBuffer {
    generation: u64,
    owner: Option<&'static str>,
    buffer: wgpu::Buffer,
    byte_len: u64,
    copy_src: bool,
}

enum PendingOp {
    Write {
        generation: u64,
        buffer: wgpu::Buffer,
        offset: u64,
        data: Vec<u8>,
    },
    Copy {
        src_generation: u64,
        dst_generation: u64,
        src: wgpu::Buffer,
        dst: wgpu::Buffer,
        src_offset: u64,
        dst_offset: u64,
        size: u64,
    },
}

impl PendingOp {
    fn dst_generation(&self) -> u64 {
        match self {
            Self::Write { generation, .. } => *generation,
            Self::Copy { dst_generation, .. } => *dst_generation,
        }
    }
}

/// Validate a `copy_from` range against wgpu's `copy_buffer_to_buffer` rules:
/// `src` must have `COPY_SRC`, offsets and `size` must be 4-byte aligned, both ranges must fit
/// without overflow, and `src` and `dst` must be distinct buffers (WebGPU forbids same-buffer
/// `copy_buffer_to_buffer`).
fn validate_copy_from(
    src_len: u64,
    src_copy_src: bool,
    dst_len: u64,
    same_buffer: bool,
    src_offset: u64,
    dst_offset: u64,
    size: u64,
) -> Result<(), BufferError> {
    if !src_copy_src {
        return Err(BufferError::NotReadable);
    }
    if !src_offset.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT)
        || !dst_offset.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT)
        || !size.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT)
    {
        return Err(BufferError::InvalidAlignment);
    }
    let src_end = src_offset
        .checked_add(size)
        .ok_or(BufferError::OutOfRange)?;
    let dst_end = dst_offset
        .checked_add(size)
        .ok_or(BufferError::OutOfRange)?;
    if src_end > src_len || dst_end > dst_len || same_buffer {
        return Err(BufferError::OutOfRange);
    }
    Ok(())
}

/// A bound range of a retained buffer, resolved for a draw.
pub struct ResolvedStorageRange {
    /// The buffer's unique generation, the key of cached bind groups.
    pub id: u64,
    pub buffer: wgpu::Buffer,
    pub offset: u64,
    pub length: u64,
}

/// Generational store of retained GPU [`StorageBufferRef`] buffers owned by `Renderer`.
#[derive(Default)]
pub struct ModStorageBuffers {
    pub(super) next_generation: u64,
    slots: Vec<Option<ModStorageBuffer>>,
    pending: Vec<PendingOp>,
    /// Generations freed since the pipelines last dropped their cached bind groups.
    released: Vec<u64>,
}

impl ModStorageBuffers {
    /// Allocate a storage buffer for `owner`. Everything is checked before the device is asked;
    /// the allocation itself sits in error scopes so a device refusal is an `Err`.
    pub fn create(
        &mut self,
        device: &wgpu::Device,
        owner: Option<&'static str>,
        desc: &StorageBufferDescriptor,
    ) -> Result<StorageBufferRef, BufferError> {
        if desc.size == 0 {
            return Err(BufferError::Empty);
        }
        if !desc.size.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT) {
            return Err(BufferError::InvalidAlignment);
        }
        if desc.size > device.limits().max_buffer_size {
            return Err(BufferError::ExceedsDeviceLimit);
        }
        let generation = self
            .next_generation
            .checked_add(1)
            .ok_or(BufferError::Unavailable)?;
        let mut usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        if desc.indirect {
            usage |= wgpu::BufferUsages::INDIRECT;
        }
        if desc.copy_src {
            usage |= wgpu::BufferUsages::COPY_SRC;
        }
        let out_of_memory = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Mod storage buffer"),
            size: desc.size,
            usage,
            mapped_at_creation: false,
        });
        let validation = pollster::block_on(validation.pop());
        let out_of_memory = pollster::block_on(out_of_memory.pop());
        if let Some(error) = validation {
            log::warn!("Sunrise: a mod storage buffer was refused by the device: {error}");
            return Err(BufferError::ExceedsDeviceLimit);
        }
        if let Some(error) = out_of_memory {
            log::warn!("Sunrise: the device has no memory for a mod storage buffer: {error}");
            return Err(BufferError::ExceedsDeviceLimit);
        }
        self.next_generation = generation;
        let entry = ModStorageBuffer {
            generation,
            owner,
            buffer,
            byte_len: desc.size,
            copy_src: desc.copy_src,
        };
        let slot = self
            .slots
            .iter()
            .position(Option::is_none)
            .unwrap_or(self.slots.len());
        if slot == self.slots.len() {
            self.slots.push(Some(entry));
        } else {
            self.slots[slot] = Some(entry);
        }
        Ok(mod_api::__private::built::storage_buffer_ref(
            generation,
            slot as u32,
        ))
    }

    /// Queue `data` for `offset` of `handle`, applied by the next [`Self::flush`].
    pub fn write_range(
        &mut self,
        owner: Option<&'static str>,
        handle: StorageBufferRef,
        offset: u64,
        data: &[u8],
    ) -> Result<(), BufferError> {
        let buf = self.get_owned(owner, handle)?;
        if !offset.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT)
            || !(data.len() as u64).is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT)
        {
            return Err(BufferError::InvalidAlignment);
        }
        let end = offset
            .checked_add(data.len() as u64)
            .ok_or(BufferError::OutOfRange)?;
        if end > buf.byte_len {
            return Err(BufferError::OutOfRange);
        }
        if !data.is_empty() {
            self.pending.push(PendingOp::Write {
                generation: buf.generation,
                buffer: buf.buffer.clone(),
                offset,
                data: data.to_vec(),
            });
        }
        Ok(())
    }

    /// Queue a GPU-to-GPU copy of `size` bytes from `src` at `src_offset` into `dst` at
    /// `dst_offset`, applied in call order with `write_range` by [`Self::flush`].
    pub fn copy_from(
        &mut self,
        owner: Option<&'static str>,
        dst: StorageBufferRef,
        src: StorageBufferRef,
        src_offset: u64,
        dst_offset: u64,
        size: u64,
    ) -> Result<(), BufferError> {
        let src_buf = self.get_owned(owner, src)?;
        let dst_buf = self.get_owned(owner, dst)?;
        validate_copy_from(
            src_buf.byte_len,
            src_buf.copy_src,
            dst_buf.byte_len,
            src == dst,
            src_offset,
            dst_offset,
            size,
        )?;
        if size > 0 {
            self.pending.push(PendingOp::Copy {
                src_generation: src_buf.generation,
                dst_generation: dst_buf.generation,
                src: src_buf.buffer.clone(),
                dst: dst_buf.buffer.clone(),
                src_offset,
                dst_offset,
                size,
            });
        }
        Ok(())
    }

    /// Apply queued writes and GPU-to-GPU copies in call order before the frame draws.
    pub fn flush(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if self.pending.is_empty() {
            return;
        }
        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut encoder: Option<wgpu::CommandEncoder> = None;
        for op in self.pending.drain(..) {
            match op {
                PendingOp::Write {
                    buffer,
                    offset,
                    data,
                    ..
                } => {
                    // Flush any preceding GPU copies before subsequent CPU writes so call order
                    // is preserved across interleaved write -> copy -> write sequences.
                    if let Some(enc) = encoder.take() {
                        queue.submit(Some(enc.finish()));
                    }
                    queue.write_buffer(&buffer, offset, &data);
                }
                PendingOp::Copy {
                    src,
                    dst,
                    src_offset,
                    dst_offset,
                    size,
                    ..
                } => {
                    let enc = encoder.get_or_insert_with(|| {
                        device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("Mod storage buffer copy"),
                        })
                    });
                    enc.copy_buffer_to_buffer(&src, src_offset, &dst, dst_offset, size);
                }
            }
        }
        if let Some(enc) = encoder {
            queue.submit(Some(enc.finish()));
        }
        if let Some(error) = pollster::block_on(validation.pop()) {
            log::warn!(
                "Sunrise: a mod storage buffer write/copy was refused by the device: {error}"
            );
        }
    }

    /// The size `handle` was created with.
    pub fn size(
        &self,
        owner: Option<&'static str>,
        handle: StorageBufferRef,
    ) -> Result<u64, BufferError> {
        self.get_owned(owner, handle).map(|buf| buf.byte_len)
    }

    /// Free `handle`'s buffer and retire it (`BufferError::Stale` thereafter), dropping its
    /// queued writes unless a queued GPU copy still reads from it. A draw already recorded keeps
    /// the buffer alive until the frame is done.
    pub fn release(
        &mut self,
        owner: Option<&'static str>,
        handle: StorageBufferRef,
    ) -> Result<(), BufferError> {
        let generation = self.get_owned(owner, handle)?.generation;
        self.slots[handle.fields().slot as usize] = None;
        let needed_by_copy = self.pending.iter().any(|op| {
            matches!(op, PendingOp::Copy { src_generation, .. } if *src_generation == generation)
        });
        if needed_by_copy {
            self.pending.retain(|op| {
                !matches!(op, PendingOp::Copy { dst_generation, .. } if *dst_generation == generation)
            });
        } else {
            self.pending.retain(|op| op.dst_generation() != generation);
        }
        self.released.push(generation);
        Ok(())
    }

    /// Release every buffer owned by a mod in `unloaded`.
    pub fn retire_unloaded(&mut self, unloaded: &BTreeSet<String>) {
        for slot in &mut self.slots {
            if slot
                .as_ref()
                .is_some_and(|buf| buf.owner.is_some_and(|id| unloaded.contains(id)))
                && let Some(buf) = slot.take()
            {
                self.pending
                    .retain(|op| op.dst_generation() != buf.generation);
                self.released.push(buf.generation);
            }
        }
    }

    /// The generations released since the last call.
    pub fn take_released(&mut self) -> Vec<u64> {
        std::mem::take(&mut self.released)
    }

    /// Resolve `slice` for a binding declared with `min_size`, checking ownership, liveness, the
    /// declared minimum and both device limits.
    pub fn resolve(
        &self,
        device_limits: &wgpu::Limits,
        owner: Option<&'static str>,
        slice: StorageBufferSlice,
        min_size: u32,
    ) -> Result<ResolvedStorageRange, BufferError> {
        let buf = self.get_owned(owner, slice.buffer)?;
        if slice.length == 0 {
            return Err(BufferError::Empty);
        }
        if !slice.length.is_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT)
            || !slice
                .offset
                .is_multiple_of(u64::from(device_limits.min_storage_buffer_offset_alignment))
        {
            return Err(BufferError::InvalidAlignment);
        }
        if slice.length < u64::from(min_size) {
            return Err(BufferError::BelowMinSize);
        }
        if slice.length > device_limits.max_storage_buffer_binding_size {
            return Err(BufferError::ExceedsBindingLimit);
        }
        let end = slice
            .offset
            .checked_add(slice.length)
            .ok_or(BufferError::OutOfRange)?;
        if end > buf.byte_len {
            return Err(BufferError::OutOfRange);
        }
        Ok(ResolvedStorageRange {
            id: buf.generation,
            buffer: buf.buffer.clone(),
            offset: slice.offset,
            length: slice.length,
        })
    }

    /// The whole buffer of `handle`, checking ownership and liveness (an indirect dispatch reads
    /// its counts from it).
    pub fn resolve_buffer(
        &self,
        owner: Option<&'static str>,
        handle: StorageBufferRef,
    ) -> Result<wgpu::Buffer, BufferError> {
        self.get_owned(owner, handle).map(|buf| buf.buffer.clone())
    }

    fn get_owned(
        &self,
        owner: Option<&'static str>,
        handle: StorageBufferRef,
    ) -> Result<&ModStorageBuffer, BufferError> {
        let fields = handle.fields();
        let Some(Some(buf)) = self.slots.get(fields.slot as usize) else {
            return Err(BufferError::Stale);
        };
        if buf.generation != fields.generation {
            return Err(BufferError::Stale);
        }
        if buf.owner != owner {
            return Err(BufferError::NotOwned);
        }
        Ok(buf)
    }
}

impl super::mod_gpu::ModGpuResources {
    /// Allocate a retained GPU [`StorageBufferRef`] on this renderer's device.
    pub fn create_storage_buffer(
        &self,
        owner: Option<&'static str>,
        desc: &StorageBufferDescriptor,
    ) -> Result<StorageBufferRef, BufferError> {
        self.storage
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .create(&self.device, owner, desc)
    }

    /// Queue a write into a retained storage buffer.
    pub fn storage_buffer_write_range(
        &self,
        owner: Option<&'static str>,
        buffer: StorageBufferRef,
        offset: u64,
        data: &[u8],
    ) -> Result<(), BufferError> {
        self.storage
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .write_range(owner, buffer, offset, data)
    }

    /// Queue a GPU-to-GPU copy between two retained storage buffers.
    pub fn storage_buffer_copy_from(
        &self,
        owner: Option<&'static str>,
        dst: StorageBufferRef,
        src: StorageBufferRef,
        src_offset: u64,
        dst_offset: u64,
        size: u64,
    ) -> Result<(), BufferError> {
        self.storage
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .copy_from(owner, dst, src, src_offset, dst_offset, size)
    }

    /// The size a retained storage buffer was created with.
    pub fn storage_buffer_size(
        &self,
        owner: Option<&'static str>,
        buffer: StorageBufferRef,
    ) -> Result<u64, BufferError> {
        self.storage
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .size(owner, buffer)
    }

    /// Free a retained storage buffer.
    pub fn storage_buffer_release(
        &self,
        owner: Option<&'static str>,
        buffer: StorageBufferRef,
    ) -> Result<(), BufferError> {
        self.storage
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .release(owner, buffer)
    }

    /// Free the retained storage buffers of mods that unloaded.
    pub fn retire_unloaded_mod_storage(&self, unloaded: &BTreeSet<String>) {
        self.storage
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retire_unloaded(unloaded);
    }

    /// Resolve a storage buffer range for a draw call whose entry declares `min_size`.
    pub fn resolve_mod_storage_range(
        &self,
        owner: Option<&'static str>,
        slice: StorageBufferSlice,
        min_size: u32,
    ) -> Result<ResolvedStorageRange, BufferError> {
        self.storage
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .resolve(&self.device.limits(), owner, slice, min_size)
    }

    /// The buffer of `handle` for an indirect dispatch.
    pub fn resolve_mod_storage_buffer(
        &self,
        owner: Option<&'static str>,
        handle: StorageBufferRef,
    ) -> Result<wgpu::Buffer, BufferError> {
        self.storage
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .resolve_buffer(owner, handle)
    }

    /// Apply the queued storage buffer writes, in order, before the frame draws.
    pub(super) fn flush_mod_storage(&self) {
        self.storage
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .flush(&self.device, &self.queue);
    }

    /// The generations of the storage buffers released since the last call.
    pub(super) fn take_released_mod_storage(&self) -> Vec<u64> {
        self.storage
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take_released()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn limits() -> wgpu::Limits {
        wgpu::Limits {
            min_storage_buffer_offset_alignment: 256,
            max_storage_buffer_binding_size: 1024,
            ..wgpu::Limits::default()
        }
    }

    #[test]
    #[ignore = "daily"]
    fn writes_and_bindings_refuse_what_the_device_limits_and_the_handle_forbid() {
        let _gpu = crate::gfx::test_gpu::lock();
        let Some((_, device, _queue)) = crate::gfx::test_gpu::optional_device() else {
            return;
        };
        let mut store = ModStorageBuffers::default();
        let handle = store
            .create(&device, None, &StorageBufferDescriptor::new(4096))
            .unwrap();
        assert_eq!(
            store.create(&device, None, &StorageBufferDescriptor::new(0)),
            Err(BufferError::Empty)
        );
        assert_eq!(
            store.create(&device, None, &StorageBufferDescriptor::new(6)),
            Err(BufferError::InvalidAlignment)
        );
        assert_eq!(
            store.create(
                &device,
                None,
                &StorageBufferDescriptor::new(device.limits().max_buffer_size + 4)
            ),
            Err(BufferError::ExceedsDeviceLimit)
        );
        // write_range: alignment, range, then queued in order and dropped by release.
        assert_eq!(
            store.write_range(None, handle, 2, &[0; 4]),
            Err(BufferError::InvalidAlignment)
        );
        assert_eq!(
            store.write_range(None, handle, 0, &[0; 6]),
            Err(BufferError::InvalidAlignment)
        );
        assert_eq!(
            store.write_range(None, handle, 4092, &[0; 8]),
            Err(BufferError::OutOfRange)
        );
        assert_eq!(
            store.write_range(None, handle, u64::MAX - 3, &[0; 8]),
            Err(BufferError::OutOfRange)
        );
        assert_eq!(
            store.write_range(Some("other"), handle, 0, &[0; 4]),
            Err(BufferError::NotOwned)
        );
        store.write_range(None, handle, 0, &[1; 8]).unwrap();
        store.write_range(None, handle, 4, &[2; 8]).unwrap();
        assert_eq!(store.pending.len(), 2);
        assert_eq!(store.size(None, handle), Ok(4096));

        // Bindings: the range limit and the offset alignment are separate from the buffer size.
        let limits = limits();
        assert!(
            store
                .resolve(&limits, None, handle.slice(256, 1024), 16)
                .is_ok()
        );
        assert_eq!(
            store
                .resolve(&limits, None, handle.slice(0, 2048), 16)
                .err(),
            Some(BufferError::ExceedsBindingLimit)
        );
        assert_eq!(
            store
                .resolve(&limits, None, handle.slice(128, 16), 16)
                .err(),
            Some(BufferError::InvalidAlignment)
        );
        assert_eq!(
            store
                .resolve(&limits, None, handle.slice(3840, 512), 16)
                .err(),
            Some(BufferError::OutOfRange)
        );
        assert_eq!(
            store.resolve(&limits, None, handle.slice(0, 0), 16).err(),
            Some(BufferError::Empty)
        );
        // A range shorter than the entry's `min_size` is refused here, not inside the render pass.
        assert_eq!(
            store.resolve(&limits, None, handle.slice(0, 4), 16).err(),
            Some(BufferError::BelowMinSize)
        );
        assert!(
            store
                .resolve(&limits, None, handle.slice(0, 16), 16)
                .is_ok()
        );

        store.release(None, handle).unwrap();
        assert!(store.pending.is_empty());
        assert_eq!(store.take_released(), vec![1]);
        assert_eq!(store.size(None, handle), Err(BufferError::Stale));
        assert_eq!(
            store.write_range(None, handle, 0, &[0; 4]),
            Err(BufferError::Stale)
        );
        assert_eq!(store.release(None, handle), Err(BufferError::Stale));
    }

    #[test]
    fn copy_from_rejects_bad_ranges_alignment_same_buffer_and_non_copy_src() {
        // Valid slice copy between distinct buffers with copy_src.
        assert_eq!(
            validate_copy_from(256, true, 512, false, 16, 32, 64),
            Ok(())
        );
        assert_eq!(validate_copy_from(256, true, 512, false, 0, 0, 0), Ok(()));

        // Source without COPY_SRC -> NotReadable.
        assert_eq!(
            validate_copy_from(256, false, 512, false, 0, 0, 64),
            Err(BufferError::NotReadable)
        );
        // Unaligned src_offset, dst_offset, or size -> InvalidAlignment.
        assert_eq!(
            validate_copy_from(256, true, 512, false, 2, 0, 64),
            Err(BufferError::InvalidAlignment)
        );
        assert_eq!(
            validate_copy_from(256, true, 512, false, 0, 6, 64),
            Err(BufferError::InvalidAlignment)
        );
        assert_eq!(
            validate_copy_from(256, true, 512, false, 0, 0, 10),
            Err(BufferError::InvalidAlignment)
        );
        // Out of bounds on src, dst, or u64 overflow -> OutOfRange.
        assert_eq!(
            validate_copy_from(256, true, 512, false, 200, 0, 64),
            Err(BufferError::OutOfRange)
        );
        assert_eq!(
            validate_copy_from(256, true, 512, false, 0, 460, 64),
            Err(BufferError::OutOfRange)
        );
        assert_eq!(
            validate_copy_from(256, true, 512, false, u64::MAX - 3, 0, 8),
            Err(BufferError::OutOfRange)
        );
        assert_eq!(
            validate_copy_from(256, true, 512, false, 0, u64::MAX - 3, 8),
            Err(BufferError::OutOfRange)
        );
        // Same-buffer copy is forbidden by WebGPU copy_buffer_to_buffer -> OutOfRange.
        assert_eq!(
            validate_copy_from(256, true, 256, true, 0, 64, 64),
            Err(BufferError::OutOfRange)
        );
    }

    #[test]
    #[ignore = "daily"]
    fn copy_from_copies_bytes_in_order_across_write_copy_write_and_release() {
        let _gpu = crate::gfx::test_gpu::lock();
        let Some((_, device, queue)) = crate::gfx::test_gpu::optional_device() else {
            return;
        };
        let mut store = ModStorageBuffers::default();
        let src = store
            .create(&device, None, &StorageBufferDescriptor::new(64).copy_src())
            .unwrap();
        let dst = store
            .create(&device, None, &StorageBufferDescriptor::new(64).copy_src())
            .unwrap();

        // 1. Write 16 bytes into src[0..16], 2. copy src[0..16] -> dst[8..24],
        // 3. release src immediately (queued write + copy must still execute cleanly),
        // 4. overwrite dst[12..16] after the copy (ordering: write -> copy -> write).
        let src_bytes: [u8; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let tail_override: [u8; 4] = [0xAA, 0xBB, 0xCC, 0xDD];
        store.write_range(None, src, 0, &src_bytes).unwrap();
        store.copy_from(None, dst, src, 0, 8, 16).unwrap();
        store.release(None, src).unwrap();
        store.write_range(None, dst, 12, &tail_override).unwrap();
        store.flush(&device, &queue);

        let dst_buf = store.resolve_buffer(None, dst).unwrap();
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("copy_from test readback"),
            size: 64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("copy_from test readback"),
        });
        encoder.copy_buffer_to_buffer(&dst_buf, 0, &staging, 0, 64);
        queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().unwrap().unwrap();
        let mapped = slice.get_mapped_range().unwrap();
        // dst[8..12] = src[0..4], dst[12..16] = tail_override, dst[16..24] = src[8..16].
        assert_eq!(&mapped[8..12], &[1, 2, 3, 4]);
        assert_eq!(&mapped[12..16], &tail_override);
        assert_eq!(&mapped[16..24], &[9, 10, 11, 12, 13, 14, 15, 16]);
        drop(mapped);
        staging.unmap();
        store.release(None, dst).unwrap();
    }
}
