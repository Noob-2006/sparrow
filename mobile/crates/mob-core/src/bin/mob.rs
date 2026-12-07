//! `mob` CLI (CPU build). See `mob_core::cli` for flags; other crates can wrap `cli::run` with their backends.
fn main() {
    mob_core::cli::run(std::env::args().skip(1).collect(), &mob_core::cli::builtin_factory);
}
