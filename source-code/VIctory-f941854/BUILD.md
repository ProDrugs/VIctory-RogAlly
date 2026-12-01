# Building the exes of the ROG Ally package

You do not need this to play: the package comes with both exes built. This is for building them yourself from this
source, the way the package's were built.

## What you need

- Windows 10 or 11, 64-bit.
- **Rust**, from <https://rustup.rs>. The exact version (1.98.1) is pinned in `rust-toolchain.toml` and installs itself
  the first time you build.
- **Microsoft's C++ build tools**: "Build Tools for Visual Studio 2022" with the workload "Desktop development with
  C++" (the MSVC compiler and the Windows SDK).

## The two exes, as in the package

Open PowerShell in this folder.

`victory-zen5.exe`, for Zen 5 processors (ROG Xbox Ally X):

```powershell
$env:RUSTFLAGS = "-C target-cpu=znver5 -Cprofile-use=$PWD\pgo\pgo1.profdata -Cllvm-args=-no-pgo-warn-mismatch"
$env:CARGO_PROFILE_DIAG_LTO = 'thin'
$env:CARGO_PROFILE_DIAG_CODEGEN_UNITS = '1'
cargo build --locked --profile diag -p victory --features diagnostics,mimalloc
```

The exe is `target\diag\victory.exe`: copy it into the package folder as `victory-zen5.exe`.

`victory.exe`, for any ROG Ally (any x86-64 processor with AVX2): the same with `-C target-cpu=x86-64-v3` in place of
`-C target-cpu=znver5`, and copy the result as `victory.exe`.

`pgo\pgo1.profdata` is the profile of a 25-minute walk through the city, used for profile-guided optimization (about 7%
faster). Leave `-Cprofile-use=...` and `-Cllvm-args=...` out of `RUSTFLAGS` to build without it.

The simplest build, for any PC (no special flags, a little slower):

```powershell
cargo build --locked --profile diag -p victory --features diagnostics,mimalloc
```

## One more step the package's exes had

The compiler leaves the build PC's folder paths inside the exe (for error messages). In the package's exes the user name
in those paths was replaced with `Owner` afterwards, in the exes' text data only; the program code is unchanged.
