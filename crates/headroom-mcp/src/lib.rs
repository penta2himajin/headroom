//! headroom-mcp: stdio JSON-RPC MCP server exposing compress/retrieve/stats.

pub mod http;
pub mod protocol;
pub mod server;

/// Test-only helpers shared by the per-module test suites.
///
/// Tests that read or mutate environment variables (`HEADROOM_MCP_TOKEN`,
/// `HEADROOM_MCP_STATS`, ...) run in the same process as tests whose
/// routers and handlers read those vars, so they must be serialized by a
/// single process-wide mutex to keep `cargo test`'s parallel threads from
/// flaking.
#[cfg(test)]
pub(crate) mod testutil {
    use std::sync::{Mutex, MutexGuard};

    static ENV_MUTEX: Mutex<()> = Mutex::new(());

    /// Acquire the process-wide env lock. Hold it for the entire test.
    pub fn env_guard() -> MutexGuard<'static, ()> {
        match ENV_MUTEX.lock() {
            Ok(guard) => guard,
            // A panicked test must not poison the whole suite.
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    /// Sets an env var for the duration of the guard, restoring (removing)
    /// it on drop.
    pub struct EnvVarGuard(&'static str);

    impl EnvVarGuard {
        pub fn set(name: &'static str, value: &str) -> Self {
            std::env::set_var(name, value);
            Self(name)
        }
    }

    impl Drop for EnvVarGuard {
        fn drop(&mut self) {
            std::env::remove_var(self.0);
        }
    }
}
