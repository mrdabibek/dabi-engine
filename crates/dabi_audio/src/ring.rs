//! Lock-free single-producer/single-consumer (SPSC) f32 ring
//! (ADR-0011 Decision 4 realtime contract).
//!
//! Storage is a preallocated `Vec<AtomicU32>` holding f32 bit patterns
//! (so `-0.0` and NaN payloads round-trip exactly), addressed by a
//! power-of-two mask, with monotonic `read`/`write` counters:
//!
//! - Producer ([`SampleRing::push_slice`], sole writer of `write`):
//!   loads `read` with Acquire (sees the consumer's released slots),
//!   stores samples with Relaxed, then publishes the new `write` index
//!   with Release — the Release store orders all prior sample stores
//!   before the index becomes visible.
//! - Consumer ([`SampleRing::pop_slice`], sole writer of `read`):
//!   loads `write` with Acquire (pairs with the producer's Release so
//!   sample stores are visible before the samples are read), loads
//!   samples with Relaxed, then publishes the new `read` index with
//!   Release so the producer's Acquire load cannot reuse a slot early.
//!
//! Contract: one producer thread + one consumer thread (the `&self`
//! receiver exists so the two ends can share an `Arc<SampleRing>`; two
//! concurrent producers or consumers are a contract violation). No
//! locks, allocation, or panics in `push_slice`/`pop_slice` — indexing
//! is purely `index & mask`. Counters wrap only after `usize::MAX`
//! samples; `len` uses `saturating_sub` and is approximate under
//! concurrency by design.

use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

/// Bounded SPSC ring of f32 samples. See module docs for the ordering
/// contract and the single-producer/single-consumer requirement.
pub struct SampleRing {
    buf: Vec<AtomicU32>,
    mask: usize,
    read: AtomicUsize,
    write: AtomicUsize,
}

impl SampleRing {
    /// Create a ring whose capacity is `capacity_pow2` rounded up to the
    /// next power of two, minimum 2. The rounded capacity is fixed for
    /// the ring's lifetime; read it back with [`SampleRing::capacity`].
    ///
    /// # Panics
    ///
    /// Panics only if the allocation itself fails (standard `Vec`
    /// behaviour for absurd capacities).
    pub fn new(capacity_pow2: usize) -> Self {
        let capacity = capacity_pow2
            .max(2)
            .checked_next_power_of_two()
            .unwrap_or_else(|| capacity_pow2.max(2));
        let buf = (0..capacity).map(|_| AtomicU32::new(0)).collect();
        Self {
            buf,
            mask: capacity - 1,
            read: AtomicUsize::new(0),
            write: AtomicUsize::new(0),
        }
    }

    /// Exact internal capacity in samples (power of two, `>= 2`).
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.buf.len()
    }

    /// Approximate number of samples currently buffered
    /// (`write - read`); exact when no producer/consumer is running.
    #[must_use]
    pub fn len(&self) -> usize {
        self.write
            .load(Ordering::Acquire)
            .saturating_sub(self.read.load(Ordering::Acquire))
    }

    /// Whether the ring currently holds no samples (approximate under
    /// concurrency, like [`SampleRing::len`]).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Push as many of `samples` as fit; returns the count written.
    /// Never blocks and never panics: when the ring is full the excess
    /// is simply not written (partial write). Producer side only (see
    /// module contract).
    pub fn push_slice(&self, samples: &[f32]) -> usize {
        // Sole producer: `write` is only stored by this thread; a
        // Relaxed load of our own index is sufficient. `read` must be
        // Acquire so slot frees published by the consumer's Release
        // are visible before we reuse those slots.
        let write = self.write.load(Ordering::Relaxed);
        let read = self.read.load(Ordering::Acquire);
        let available = self.capacity() - write.wrapping_sub(read);
        let count = samples.len().min(available);
        for (i, sample) in samples[..count].iter().enumerate() {
            self.buf[(write + i) & self.mask].store(sample.to_bits(), Ordering::Relaxed);
        }
        // Release: all sample stores above happen-before any consumer
        // that Acquire-loads the new write index.
        self.write
            .store(write.wrapping_add(count), Ordering::Release);
        count
    }

    /// Pop up to `out.len()` samples into `out`; returns the count read.
    /// The remainder of `out` (beyond the returned count) is left
    /// untouched — callers zero-fill underrun tails themselves (the cpal
    /// callback does). Consumer side only.
    pub fn pop_slice(&self, out: &mut [f32]) -> usize {
        let read = self.read.load(Ordering::Relaxed);
        // Acquire pairs with the producer's Release store: sample values
        // are visible before we read them, and the new read index is
        // published with Release below.
        let write = self.write.load(Ordering::Acquire);
        let available = write.wrapping_sub(read).min(self.capacity());
        let count = out.len().min(available);
        for (i, slot) in out[..count].iter_mut().enumerate() {
            *slot = f32::from_bits(self.buf[(read + i) & self.mask].load(Ordering::Relaxed));
        }
        self.read.store(read.wrapping_add(count), Ordering::Release);
        count
    }

    /// Drop all buffered samples (`read := write`). Only call when no
    /// producer/consumer operation is in flight — the ring gives no
    /// happens-before guarantee for samples racing a concurrent push.
    pub fn clear(&self) {
        let write = self.write.load(Ordering::Acquire);
        self.read.store(write, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|s| s.to_bits()).collect()
    }

    #[test]
    fn capacity_rounds_up_to_pow2_min_2() {
        assert_eq!(SampleRing::new(0).capacity(), 2);
        assert_eq!(SampleRing::new(1).capacity(), 2);
        assert_eq!(SampleRing::new(2).capacity(), 2);
        assert_eq!(SampleRing::new(3).capacity(), 4);
        assert_eq!(SampleRing::new(5).capacity(), 8);
        assert_eq!(SampleRing::new(8).capacity(), 8);
        assert_eq!(SampleRing::new(9).capacity(), 16);
    }

    #[test]
    fn roundtrip_preserves_exact_bits() {
        let ring = SampleRing::new(8);
        let input = [
            0.0f32,
            -0.0,
            1.5,
            -2.25,
            f32::from_bits(0x7fc0_0042), // NaN with payload
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0x0000_0001), // smallest denormal
        ];
        assert_eq!(ring.push_slice(&input), 8);
        assert_eq!(ring.len(), 8);
        assert!(!ring.is_empty());
        let mut out = [123.0f32; 8];
        assert_eq!(ring.pop_slice(&mut out), 8);
        assert_eq!(bits(&out), bits(&input));
        assert!(ring.is_empty());
        assert_eq!(ring.len(), 0);
    }

    #[test]
    fn full_ring_pushes_partial_and_drops_excess() {
        let ring = SampleRing::new(4);
        assert_eq!(ring.push_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), 4);
        assert_eq!(ring.len(), 4);
        assert_eq!(ring.push_slice(&[7.0]), 0);
        let mut out = [0.0f32; 6];
        assert_eq!(ring.pop_slice(&mut out), 4);
        assert_eq!(bits(&out[..4]), bits(&[1.0, 2.0, 3.0, 4.0]));
        // Remainder untouched by pop.
        assert_eq!(bits(&out[4..]), bits(&[0.0, 0.0]));
    }

    #[test]
    fn empty_pop_returns_zero_and_leaves_out_untouched() {
        let ring = SampleRing::new(4);
        let mut out = [42.0f32; 3];
        assert_eq!(ring.pop_slice(&mut out), 0);
        assert_eq!(bits(&out), bits(&[42.0, 42.0, 42.0]));
        assert_eq!(ring.push_slice(&[]), 0);
        assert!(ring.is_empty());
    }

    #[test]
    fn partial_pop_leaves_remainder_untouched() {
        let ring = SampleRing::new(8);
        assert_eq!(ring.push_slice(&[1.0, 2.0]), 2);
        let mut out = [42.0f32; 4];
        assert_eq!(ring.pop_slice(&mut out), 2);
        assert_eq!(bits(&out), bits(&[1.0, 2.0, 42.0, 42.0]));
    }

    #[test]
    fn wrap_around_many_cycles() {
        let ring = SampleRing::new(8);
        let mut produced = 0.0f32;
        let mut consumed = 0.0f32;
        for _ in 0..200 {
            let chunk = [produced, produced + 1.0, produced + 2.0];
            assert_eq!(ring.push_slice(&chunk), 3);
            produced += 3.0;
            let mut out = [0.0f32; 3];
            assert_eq!(ring.pop_slice(&mut out), 3);
            assert_eq!(
                bits(&out),
                bits(&[consumed, consumed + 1.0, consumed + 2.0])
            );
            consumed += 3.0;
        }
        assert!(ring.is_empty());
    }

    #[test]
    fn clear_drops_buffered_samples() {
        let ring = SampleRing::new(8);
        assert_eq!(ring.push_slice(&[1.0, 2.0, 3.0]), 3);
        ring.clear();
        assert!(ring.is_empty());
        assert_eq!(ring.len(), 0);
        let mut out = [7.0f32; 2];
        assert_eq!(ring.pop_slice(&mut out), 0);
        assert_eq!(bits(&out), bits(&[7.0, 7.0]));
        // Ring is reusable after clear.
        assert_eq!(ring.push_slice(&[9.0]), 1);
        assert_eq!(ring.pop_slice(&mut out), 1);
        assert_eq!(bits(&out), bits(&[9.0, 7.0]));
    }

    #[test]
    fn concurrent_spsc_scoped_threads_exact_sequence() {
        const TOTAL: usize = 10_000;
        let ring = Arc::new(SampleRing::new(64));
        let producer_ring = Arc::clone(&ring);
        let consumer_ring = Arc::clone(&ring);

        let consumer = std::thread::scope(|scope| {
            let producer = scope.spawn(move || {
                let mut next = 0usize;
                while next < TOTAL {
                    // Small chunks force wrap-around under contention.
                    // Values are the index bit patterns, so the check is
                    // exact for every i (no float precision involved).
                    let end = (next + 7).min(TOTAL);
                    let chunk: Vec<f32> = (next..end)
                        .map(|i| f32::from_bits(u32::try_from(i).expect("index fits u32")))
                        .collect();
                    let mut written = 0;
                    while written < chunk.len() {
                        let n = producer_ring.push_slice(&chunk[written..]);
                        written += n;
                        if n == 0 {
                            std::thread::yield_now();
                        }
                    }
                    next = end;
                }
            });

            let mut received = 0usize;
            let mut buf = [0.0f32; 13];
            while received < TOTAL {
                let n = consumer_ring.pop_slice(&mut buf);
                for sample in &buf[..n] {
                    assert_eq!(
                        sample.to_bits(),
                        u32::try_from(received).expect("index fits u32")
                    );
                    received += 1;
                }
                if n == 0 {
                    std::thread::yield_now();
                }
            }
            producer.join().expect("producer thread panicked");
            received
        });

        assert_eq!(consumer, TOTAL);
        assert!(ring.is_empty());
    }
}
