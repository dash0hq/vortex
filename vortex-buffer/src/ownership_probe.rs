// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! DAT-558 counting-only instrumentation. Never use this build for latency measurements.
#![allow(missing_docs)]

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::ops::Deref;
use std::sync::Arc;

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
}

pub fn start(limit: usize) {
    assert!(limit > 0);
    COUNTERS.with(|slot| {
        let mut slot = slot.borrow_mut();
        assert!(slot.is_none());
        *slot = Some(Snapshot { limit, ..Snapshot::default() });
    });
}

pub fn finish() -> Snapshot {
    COUNTERS.with(|slot| slot.borrow_mut().take().expect("probe is active"))
}

pub fn work(name: &str, amount: u64) {
    COUNTERS.with(|slot| {
        if let Some(snapshot) = slot.borrow_mut().as_mut() {
            *snapshot.work.entry(name.to_owned()).or_default() += amount;
        }
    });
}

fn record<T: ?Sized>(arc: &Arc<T>, kind: &'static str, update: impl FnOnce(&mut Counts)) {
    let key = (kind, Arc::as_ptr(arc).cast::<()>() as usize);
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
}

impl<T: ?Sized> CountedArc<T> {
    pub fn created(inner: Arc<T>, kind: &'static str) -> Self {
        record(&inner, kind, |counts| counts.created += 1);
        Self { inner: Some(inner), kind }
    }

    pub fn retained(inner: Arc<T>, kind: &'static str) -> Self {
        record(&inner, kind, |counts| counts.retained += 1);
        Self { inner: Some(inner), kind }
    }
}

impl<T> CountedArc<T> {
    pub fn try_unwrap(mut self) -> Result<T, Self> {
        let inner = self.inner.take().expect("owner is present");
        let key = (self.kind, Arc::as_ptr(&inner) as usize);
        record(&inner, self.kind, |counts| counts.unwrap_attempts += 1);
        match Arc::try_unwrap(inner) {
            Ok(value) => {
                COUNTERS.with(|slot| {
                    if let Some(snapshot) = slot.borrow_mut().as_mut()
                        && let Some(counts) = snapshot.owners.get_mut(&key)
                    {
                        counts.unwrapped += 1;
                    }
                });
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
        Self::retained(Arc::clone(self), self.kind)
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
        if let Some(inner) = &self.inner {
            record(inner, self.kind, |counts| counts.released += 1);
        }
    }
}
