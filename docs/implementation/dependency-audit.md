# Dependencies in the Rust workspace

All five workspace crates use Rust. For JSON and SHA-256, the planner uses Serde and RustCrypto. Numerical solvers use the Rust standard library. Cargo resolves the same dependency versions for all four binaries (`margot-rs`, `margot-run`, `margot-plan` and `margot-bench-learner`) through the workspace lockfile.

The workspace enables `serde_json`’s `float_roundtrip` feature so every JSON reader recovers finite binary64 values exactly, including in standalone planner and learner builds. The engine also enables `raw_value` to verify checkpoint payloads. Both features use the existing 21 registry packages.

Enabled features come from `cargo metadata --locked --offline --format-version 1`. Inspection covered the locked manifests, Rust source, build scripts and target declarations. All 21 registry packages have Rust targets. Build scripts probe the compiler and platform. The numerical and hashing paths use Rust implementations. On x86, x86-64 and AArch64, Cargo compiles `cpufeatures` as an unconditional target dependency of `sha2`. Cargo compiles `libc` for `cpufeatures` on AArch64 Apple, Linux and Android targets. With `force-soft`, SHA-256 uses the software implementation on all targets.

Every workspace library and binary declares `#![forbid(unsafe_code)]`. The last column records whether the dependency's library root declares the same prohibition. A workspace lint applies only to workspace code. The software SHA-256 wrapper uses unsafe Rust to convert block slices.

| Package | Locked version | Enabled features | Role in the Rust build | Library attribute |
|---|---|---|---|---|
| `margot-core` | 0.11.0 | — | Planner and shared split algorithm | `forbid` |
| `margot-data` | 0.11.0 | — | Cohort, views and policy arithmetic | `forbid` |
| `margot-learners` | 0.11.0 | — | Solvers and comparison runner | `forbid` |
| `margot-engine` | 0.11.0 | — | Nested ensembles, checkpoints and 2-to-64-occasion estimation | `forbid` |
| `margot-sdr` | 0.11.0 | — | Multi-occasion SDR recursion and inference for contrasts within the cohort | `forbid` |
| `serde` | 1.0.228 | default, derive, serde_derive, std | Serialisation traits | `unset` |
| `serde_json` | 1.0.149 | default, float_roundtrip, raw_value, std | Encodes and decodes JSON | `unset` |
| `sha2` | 0.10.9 | force-soft, std | Software SHA-256 for the planner and for identifying engine builds | `unset` |
| `block-buffer` | 0.10.4 | — | Input blocks for hashing | `unset` |
| `cfg-if` | 1.0.5 | — | Conditional Rust items | `unset` |
| `cpufeatures` | 0.2.17 | — | CPU capabilities | `unset` |
| `crypto-common` | 0.1.7 | std | Cryptographic traits | `forbid` |
| `digest` | 0.10.7 | alloc, block-buffer, core-api, default, std | Hashing | `forbid` |
| `generic-array` | 0.14.7 | more_lengths | Arrays of known length | `unset` |
| `itoa` | 1.0.18 | — | Integer formatting | `unset` |
| `libc` | 0.2.191 | — | Bindings to system calls | `unset` |
| `memchr` | 2.8.0 | alloc, std | Byte search | `unset` |
| `proc-macro2` | 1.0.107 | proc-macro | Compiler tokens for derive macros | `unset` |
| `quote` | 1.0.47 | proc-macro | Token generation | `unset` |
| `serde_core` | 1.0.228 | result, std | Serialisation primitives | `unset` |
| `serde_derive` | 1.0.228 | default | Derive macros | `unset` |
| `syn` | 2.0.119 | clone-impls, derive, parsing, printing, proc-macro | Syntax for derive macros | `unset` |
| `typenum` | 1.20.1 | — | Integers encoded as types | `forbid` |
| `unicode-ident` | 1.0.27 | — | Unicode identifiers | `unset` |
| `version_check` | 0.9.5 | — | Compiler detection | `unset` |
| `zmij` | 1.0.21 | — | Floating-point formatting | `unset` |

To inspect the selected dependency paths for a particular build target, run `cargo tree --locked -e features --target <target-triple>`.
