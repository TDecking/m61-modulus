# Project Overview

`m61-modulus` is a small Rust library for arithmetic modulo the Mersenne prime `2^61 - 1`. It
lets authors of bignum implementations verify results cheaply: repeat an operation in modular
arithmetic and compare, instead of checking it against a slower reference implementation. It
provides the integer type `M61` and the trait `M61Reduction`, which reduces slices of unsigned
integers using SIMD where available and optionally several threads. It also works without the
standard library. Since the crate exists to find errors in other code, a wrong result is the worst
possible bug.

## Repository Structure

- `Cargo.toml` – package manifest, including features and the minimum Rust version.
- `README.md` – short introduction with a link to the documentation.
- `LICENSE-APACHE`, `LICENSE-MIT` – texts of the two licenses.
- `.github/workflows/ci.yml` – the CI configuration.
- `src/` – the entire library, including its unit tests.
  - `lib.rs` – crate documentation, `M61Reduction`, and the choice between SIMD and fallback.
  - `definition.rs` – the `M61` type, its operators and conversions, and `final_reduction`.
  - `fallback.rs` – scalar reduction, also the reference for the SIMD tests.
  - `parallelized.rs` – multithreaded reduction, only available with `std`.
  - `simd/` – one file per SIMD backend, plus the selection logic.
    - `mod.rs` – compile-time choice of the backend.
    - `two_lanes.rs` – macro that defines the SSE2, NEON and wasm32 backends and their tests.
    - `x86_lookup.rs` – runtime choice of the backend on x86_64.
    - `sse2.rs`, `avx2.rs`, `avx512.rs` – x86_64 backends.
    - `neon.rs` – aarch64 backend.
    - `wasm_simd128.rs` – wasm32 backend.

`target/` and `Cargo.lock` are generated and ignored by Git.

## Build & Development Commands

There is no separate install step. Cargo fetches the dependencies on the first build.

```sh
# Build and type-check
cargo check
cargo build
cargo build --no-default-features         # no_std build

# Format and lint
cargo fmt --check
cargo clippy --all-targets
cargo clippy --all-targets --no-default-features

# Test
cargo test                                # unit tests and doctests
cargo test --no-default-features          # also tests the `no_std` feature detection
cargo +nightly miri test                  # uses SIMD as well, SSE2 by default on x86_64
cargo test --target i686-unknown-linux-gnu  # fallback on a 32-bit target

# Debug: run matching tests only and show their output
cargo test --lib reduce_u8_max -- --nocapture

# Documentation
cargo doc --no-deps --open
```

The 32-bit tests need a Linux host with the 32-bit C toolchain, such as `gcc-multilib` on Debian and
Ubuntu. On other hosts, run them with Miri, as described in the testing strategy.

This is a library, so there is nothing to run.

Type-check the backends that are not compiled on the host. This needs a nightly toolchain with the
`rust-src` component:

```sh
cargo +nightly check -Zbuild-std=core --no-default-features --target aarch64-unknown-none

# SIMD backend on wasm32; without the flag, the fallback is built
RUSTFLAGS="-C target-feature=+simd128" \
  cargo +nightly check -Zbuild-std=core --no-default-features --target wasm32-unknown-unknown
```

The crate is published on crates.io. Only the maintainer publishes a release:

1. Update `version` in `Cargo.toml`.
2. Commit with the version as the summary line and all notable changes as a bullet list. These
   commit messages replace a changelog.
3. Push the commit and wait until CI passes.
4. Check that the AVX-512 tests ran on a CPU that supports them, not only under Miri. CI only
   emulates such a CPU, in the `test-avx512-sde` job.
5. Publish the crate and tag the commit:

```sh
cargo publish --dry-run
cargo publish
git tag v<version>
git push origin v<version>
```

## Code Style & Conventions

- Use the default `rustfmt` style. There is no `rustfmt.toml` or `clippy.toml`.
- Clippy must not report any warnings.
- The edition is 2024 and the minimum Rust version is 1.89, the first one with stable AVX-512
  intrinsics.
- Reduction functions are named `reduce_<type>`, the inner loop of a backend `reduction_core`.
- Tests are named `<function>_max` for all-ones input and `<function>_correct` for comparisons
  with a reference.
- Each file that implements an algorithm explains it in its module documentation. Keep that in
  sync with the code.
- Justify `unsafe` blocks with a `// SAFETY:` comment.
- Use the following convention for structuring imports
  - Imports are to in the following order:
    1. Standard library imports such as `core` or `std`
    2. Library imports from dependencies or dev-dependencies.
    3. Imports using `crate`.
    4. Imports using `super`.
  - Gropus of imports are to be separated by an empty line to avoid a change by `rustfmt`.
- Generate repetitive implementations with a local `macro_rules!` macro, as in `definition.rs`.

There is no formal commit template. Existing commits use a short summary line, followed by a
bullet list if there are several changes:

```text
<Short summary>

* <Change>
* <Another change>
```

## Architecture Notes

```mermaid
flowchart TD
    user["Caller"] --> trait["M61Reduction (lib.rs)"]
    trait -->|reduce_m61| impl{"implementation (lib.rs)"}
    trait -->|reduce_m61_parallelized| par["parallelized.rs"]
    par -->|per chunk| trait
    impl -->|no SIMD backend| fallback["fallback.rs"]
    impl -->|SIMD target| simd{"simd/mod.rs"}
    simd -->|aarch64| neon["neon.rs"]
    simd -->|wasm32| wasm["wasm_simd128.rs"]
    simd -->|x86_64, avx512bw static| avx512["avx512.rs"]
    simd -->|x86_64, otherwise| lookup{"x86_lookup.rs"}
    lookup --> sse2["sse2.rs"]
    lookup --> avx2["avx2.rs"]
    lookup --> avx512
    fallback --> result["M61 (definition.rs)"]
    neon --> result
    wasm --> result
    sse2 --> result
    avx2 --> result
    avx512 --> result
```

**Data flow.** `M61Reduction` is implemented for `[u8]`, `[u16]`, `[u32]`, `[u64]` and `[usize]`.
A slice is a number in little-endian digit order: the least significant digit comes first. Each
backend processes it from the most significant end using Horner's method and finishes with
`final_reduction`, which returns an `M61`.

**Backend selection.** `implementation` in `lib.rs` is an alias chosen at compile time:

- `simd/mod.rs` on little-endian x86_64 and aarch64, and on wasm32 with `simd128`. This
  also applies under Miri.
- `fallback.rs` everywhere else. This includes wasm64, because `core::arch::wasm64` is unstable.

On x86_64, the AVX-512 backend is used directly if `avx512bw` (which implies `avx512f`) is enabled
statically. Otherwise `x86_lookup.rs` detects the CPU features on the first call and caches
function pointers in atomics. It has two detection paths: the `std` macro, and hand-written
`cpuid`/`xgetbv` code for `no_std`. Change both together. Miri does not support `cpuid`, so there
the `no_std` path only considers statically enabled features.

**Parallel version.** `parallelized.rs` splits a slice into chunks and scales each partial result
by a power of two. `THRESHOLD` is kept small in test builds, so that tests with short inputs still spawn threads.

**Invariants.**

- An `M61` always holds a value in `0..MODULUS`. The derived `Eq`, `Ord` and `Hash` rely on this.
  Constructing `M61(x)` directly requires `x` to be reduced already. Otherwise use `M61::from`.
- `final_reduction` subtracts the modulus at most twice. It is not a general reduction.
- The shifts and masks in each `reduction_core` follow from its number `n` of 64-bit lanes. The
  accumulator is multiplied by `2^(64n) mod (2^61 - 1) = 2^(3n)`: shift left by `3n`, shift right
  by `61 - 3n`, and mask with `MODULUS >> 3n`.
- SIMD loads from the input slice must be unaligned, and must not access memory past its end.

## Testing Strategy

**Unit tests** live in `tests` modules next to the code and partly use `quickcheck`. **Doctests** in
`lib.rs` cover the public API. `cargo test` runs both. There are no integration or end-to-end
tests.

Each SIMD backend has the same tests, which compare it with `crate::fallback`. For SSE2, NEON and
wasm32, they are part of the macro in `two_lanes.rs`, AVX2 and AVX-512 have their own copies:

- `reduce_*_max` uses all-ones input with lengths from 0 to `MAX_LEN` (defined in `lib.rs`)
  to stress carries and tails.
- `reduce_*_correct` uses random input from `quickcheck`.

Know the limits of a passing run:

- The AVX2 and AVX-512 tests return early and still pass if the CPU lacks the feature. Check that
  the machine supports it before relying on them.
- `cargo test --no-default-features` still links `std`, because the tests need it. It covers the
  `no_std` feature detection, but only a build shows that the crate works without `std`.
- Backends for other architectures are not compiled on the host.

After changing a `cfg` condition in `lib.rs`, `simd/mod.rs` or `x86_lookup.rs`, also check static
builds:

```sh
RUSTFLAGS="-C target-feature=+avx2" cargo test
RUSTFLAGS="-C target-feature=+avx512f" cargo build
RUSTFLAGS="-C target-feature=+avx512bw" cargo build
```

Running tests from the last two configurations on a CPU without AVX-512 crashes with an illegal
instruction.

Miri executes the same backend as a normal build, even if the CPU does not support it. It only
detects statically enabled features. Each of these runs takes a few minutes:

```sh
# SSE2
cargo +nightly miri test --lib
# AVX2
RUSTFLAGS="-C target-feature=+avx2" cargo +nightly miri test --lib
# AVX-512
RUSTFLAGS="-C target-feature=+avx512bw" cargo +nightly miri test --lib
# NEON
cargo +nightly miri test --lib --target aarch64-unknown-linux-gnu
# Fallback; only the doctests reach it here, but all SIMD tests also use it as the reference
cargo +nightly miri test --target i686-unknown-linux-gnu
```

**CI** runs on GitHub Actions for every pull request and every push to `main`:

- `lint` checks formatting and runs Clippy with and without `std`.
- `test` runs the tests natively on x86_64 and aarch64, in debug and release mode, with and without
  `std`.
- `test-avx512-sde` runs the tests in Intel SDE, which emulates a CPU with AVX-512. It covers both
  the runtime detection and a static AVX-512 build, with and without `std`.
- `test-avx2-static` runs the tests of a static AVX2 build.
- `wasm` runs the tests of the wasm32 SIMD backend in Wasmtime, without `std`.
- `no-std` builds the fallback for `thumbv7em-none-eabihf`, a target without a standard library.
- `miri` runs the tests of the SSE2, AVX2 and AVX-512 backends under Miri, each on its own.

All jobs treat compiler warnings as errors.

SSE2, NEON and wasm32 share their definition in `two_lanes.rs`, so only SSE2 runs under Miri. The
intrinsics and helper functions of each backend are not shared. After changing those in `neon.rs`,
run its tests under Miri yourself.

CI does not check the following, so do it yourself if a change affects it:

- The documentation: `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps`.
- The minimum Rust version: `cargo +1.89 check`.
- 32-bit x86 and wasm64. The fallback is only tested as the reference for the SIMD backends.

## Security & Compliance

- **Secrets:** The project needs none for building or testing. Never commit credentials such as a
  crates.io token.
- **Dependencies:** `cfg-if` is the only regular dependency, `quickcheck` the only development
  dependency. The goal is to have no regular dependencies at all. Once the minimum Rust version is
  at least 1.95, replace `cfg-if` with the standard `cfg_select!` macro.
- **Unsafe code:** The SIMD backends use raw pointers and intrinsics. Every intrinsic's required
  CPU feature must be covered by both `#[target_feature]` and the detection that selects the
  backend. Passing tests do not prove this, because the test machine may support more than is
  checked.
- **License:** The crate is licensed under `MIT OR Apache-2.0`.

## Agent Guardrails

- Do not edit `LICENSE-APACHE` or `LICENSE-MIT`.
- Do not commit `target/` or `Cargo.lock`.
- Do not commit, push, publish or change the version number unless asked to.
- Do not add dependencies, raise the minimum Rust version or change the public API unless asked to.
- Do not weaken or delete a test to make it pass.
- Run the format, lint, test and `no_std` build commands before reporting a change as finished.
- State which backends were only compiled or skipped, and not actually executed.
- The maintainer reviews every change before it is merged. Do not merge changes yourself.

## Extensibility Hooks

**Feature flags.** `std` is the only one and is enabled by default. It provides
`reduce_m61_parallelized`. Without it, the crate is `no_std`.

**Environment variables.** The crate reads none. `RUSTFLAGS` influences which backend is compiled,
as described above.

**Adding a SIMD backend:**

1. Create a file in `src/simd/` that exports `reduce_u8`, `reduce_u16`, `reduce_u32` and
   `reduce_u64`, each callable as `unsafe fn(&[T]) -> M61`.
2. Derive the shifts and masks from the number of lanes, as described in the invariants.
3. Add the target to the `cfg` conditions in `src/lib.rs` and `src/simd/mod.rs`.
4. On x86_64, extend both detection paths and `select` in `src/simd/x86_lookup.rs`.
5. Copy the tests of an existing backend.

For 128-bit vectors, use `make_two_lane_version!` from `src/simd/two_lanes.rs` instead. It covers
steps 2 and 5 and only needs some intrinsic names and some small predefined functions.

## Further Reading

- [README.md](README.md) – introduction and license.
- [src/lib.rs](src/lib.rs) – usage examples and background.
- [src/fallback.rs](src/fallback.rs) – the basic reduction algorithm.
- [src/simd/mod.rs](src/simd/mod.rs) – the generalized Horner's method used by the SIMD backends.
- [src/simd/x86_lookup.rs](src/simd/x86_lookup.rs) – runtime feature detection.
- [src/parallelized.rs](src/parallelized.rs) – how the parallel version combines its chunks.
- [API documentation](https://docs.rs/m61-modulus/latest/m61_modulus) on docs.rs.

There is no `docs/` directory and there are no ADRs.
