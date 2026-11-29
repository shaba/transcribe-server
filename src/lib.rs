pub mod api;
pub mod audio;
pub mod auth;
pub mod chunk;
pub mod config;
pub mod engine;
pub mod server;

/// Lock a mutex and recover its contents after a panic instead of propagating
/// the poison. Every lock in this crate holds plain state that stays valid
/// after a panic, so poisoning is not a reason to fail the next request.
pub(crate) fn lock_unpoisoned<T>(mutex: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}
