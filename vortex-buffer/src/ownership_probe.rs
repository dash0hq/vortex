// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! DAT-558 counting-only instrumentation. Never use this build for latency measurements.
#![allow(missing_docs)]

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::ops::Deref;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

static ENABLED: AtomicBool = AtomicBool::new(true);
static NEXT_THREAD: AtomicUsize = AtomicUsize::new(1);

#[derive(Clone, Debug, Default)]
pub struct Counts {
    pub created: u64,
    pub retained: u64,
    pub released: u64,
    pub unwrap_attempts: u64,
    pub unwrapped: u64,
}

#[derive(Debug, Default)]
pub struct Snapshot {
    pub owners: BTreeMap<(&'static str, usize), Counts>,
    pub work: BTreeMap<String, u64>,
    pub overflow: u64,
    limit: usize,
}

thread_local! {
    static COUNTERS: RefCell<Option<Snapshot>> = const { RefCell::new(None) };
    static THREAD: usize = NEXT_THREAD.fetch_add(1, Ordering::Relaxed);
    static SEQUENCE: Cell<usize> = const { Cell::new(0) };
}

pub fn set_enabled(enabled: bool) {
    ENABLED.store(enabled, Ordering::SeqCst);
}

fn allocation_id() -> usize {
    const STRIDE: usize = 1 << 40;
    THREAD.with(|thread| {
        SEQUENCE.with(|sequence| {
            let next = sequence
                .get()
                .checked_add(1)
                .expect("owner sequence overflow");
            assert!(next < STRIDE);
            sequence.set(next);
            thread
                .checked_mul(STRIDE)
                .and_then(|base| base.checked_add(next))
                .expect("owner identity overflow")
        })
    })
}

pub fn start(limit: usize) {
    assert!(limit > 0);
    COUNTERS.with(|slot| {
        let mut slot = slot.borrow_mut();
        assert!(slot.is_none());
        *slot = Some(Snapshot {
            limit,
            ..Snapshot::default()
        });
    });
}

pub fn finish() -> Snapshot {
    COUNTERS.with(|slot| slot.borrow_mut().take().expect("probe is active"))
}

pub fn work(name: &str, amount: u64) {
    if !ENABLED.load(Ordering::Relaxed) {
        return;
    }
    COUNTERS.with(|slot| {
        if let Some(snapshot) = slot.borrow_mut().as_mut() {
            *snapshot.work.entry(name.to_owned()).or_default() += amount;
        }
    });
}

fn record(id: usize, kind: &'static str, update: impl FnOnce(&mut Counts)) {
    if !ENABLED.load(Ordering::Relaxed) {
        return;
    }
    let key = (kind, id);
    let _ = COUNTERS.try_with(|slot| {
        if let Some(snapshot) = slot.borrow_mut().as_mut() {
            if snapshot.owners.len() >= snapshot.limit && !snapshot.owners.contains_key(&key) {
                snapshot.overflow += 1;
                return;
            }
            update(snapshot.owners.entry(key).or_default());
        }
    });
}

#[derive(Debug)]
pub struct CountedArc<T: ?Sized> {
    inner: Option<Arc<T>>,
    kind: &'static str,
    id: usize,
}

impl<T: ?Sized> CountedArc<T> {
    pub fn created(inner: Arc<T>, kind: &'static str) -> Self {
        let id = allocation_id();
        record(id, kind, |counts| counts.created += 1);
        Self {
            inner: Some(inner),
            kind,
            id,
        }
    }

    pub fn retained(inner: Arc<T>, kind: &'static str) -> Self {
        // External plugin owners stay alive in the session throughout counting.
        let id = Arc::as_ptr(&inner).cast::<()>() as usize;
        record(id, kind, |counts| counts.retained += 1);
        Self {
            inner: Some(inner),
            kind,
            id,
        }
    }
}

impl<T> CountedArc<T> {
    pub fn try_unwrap(mut self) -> Result<T, Self> {
        let inner = self.inner.take().expect("owner is present");
        let key = (self.kind, self.id);
        record(self.id, self.kind, |counts| counts.unwrap_attempts += 1);
        match Arc::try_unwrap(inner) {
            Ok(value) => {
                if ENABLED.load(Ordering::Relaxed) {
                    COUNTERS.with(|slot| {
                        if let Some(snapshot) = slot.borrow_mut().as_mut()
                            && let Some(counts) = snapshot.owners.get_mut(&key)
                        {
                            counts.unwrapped += 1;
                        }
                    });
                }
                Ok(value)
            }
            Err(inner) => {
                self.inner = Some(inner);
                Err(self)
            }
        }
    }
}

impl<T: ?Sized> Clone for CountedArc<T> {
    fn clone(&self) -> Self {
        let inner = Arc::clone(self);
        record(self.id, self.kind, |counts| counts.retained += 1);
        Self {
            inner: Some(inner),
            kind: self.kind,
            id: self.id,
        }
    }
}

impl<T: ?Sized> Deref for CountedArc<T> {
    type Target = Arc<T>;

    fn deref(&self) -> &Self::Target {
        self.inner.as_ref().expect("owner is present")
    }
}

impl<T: ?Sized> Drop for CountedArc<T> {
    fn drop(&mut self) {
        if self.inner.is_some() {
            record(self.id, self.kind, |counts| counts.released += 1);
        }
    }
}
