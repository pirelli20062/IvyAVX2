# IvyAVX2

**English** | [Русский](README.ru.md)

**Run 64-bit AVX2 applications on AVX1-capable Linux CPUs.**

IvyAVX2 is an experimental DynamoRIO client that translates AVX2, FMA3,
BMI1/BMI2, LZCNT, MOVBE, and ADX instructions at runtime into sequences
available on Intel Ivy Bridge. Its main target is the Xeon E5 v2 family,
including the E5-2697 v2. You do not need the application's source code
or a rebuild.

The repository is named **IvyAVX2**. The library, commands, and configuration
keep the technical name `avx2_to_avx1`.

## Use cases

| Task | What the project provides | Requirements and limits |
|---|---|---|
| Run an existing Linux binary built with AVX2 / `-march=haswell` | Translates supported instructions without modifying the binary | Other dependencies and required CPU extensions must still be available |
| Pass a startup check that says “requires AVX2” | `-cpuid_mode spoof` reports the emulated extensions | Spoofing CPUID does not implement every modern instruction |
| Check your AVX2 build on an older server | `mask`, `-verify`, counters, and differential tests | Verifying computation requires an independent reference |
| Explore dynamic binary translation | Instruction generators, a loop fuzzer, and microbenchmarks | Performance depends on the workload and settings |
| Experiment with Windows applications through Wine / Proton | Launch wrappers and a DynamoRIO patch | 64-bit code only; experimental, with no general game compatibility guarantee |

If an application offers its own SSE/AVX path or an Ivy Bridge build,
compare it with translation first: that path is usually preferable for
performance. Compatibility with llama.cpp, ffmpeg, OpenCV, and individual
games must be tested separately.

## How it works

DynamoRIO builds a cache of executable application blocks. The client finds
instructions listed in the [translation table](src/optable.def) and rewrites
them before execution: 256-bit integer operations are split into two 128-bit
halves, while other instructions use specialized sequences or software
handlers. The original executable file is unchanged.

Liveness analysis, a cache of upper YMM halves, and loop optimizations reduce
temporary register spills. See the [design notes](docs/DESIGN.md) and
[supported instruction forms](docs/INSTRUCTIONS.md), both in Russian.

## Requirements and verified status

- Linux x86-64 and a 64-bit application.
- An Ivy Bridge feature set, including AVX and F16C, and an OS with YMM state
  support. CPUs without AVX are outside the target platform.
- GCC with C++17 support, CMake ≥ 3.16, Ninja, Python 3, Git, and curl.
- Baseline DynamoRIO version: **11.3.0**, tag `release_11.3.0-1`.
  Other versions have not been separately verified.

Validation on December 10, 2026, using a **Xeon E5-2697 v2 without AVX2**:
the client built successfully, both CPUID tests passed, and 9,466 test cases
× 2 inputs executed under the translator with `-verify -fma_mode exact`.
The scanner found no instructions in the client library that it classifies
as unavailable on Ivy Bridge.

The local check verifies execution; that machine has no independent AVX2
reference. A separate differential run on an AVX2 host in GitHub Actions
passed **all 26 tests** — [validation results](https://github.com/pirelli20062/IvyAVX2/actions/runs/48562919398).
This does not guarantee compatibility with every application.
See the [project review](docs/PROJECT_REVIEW.md), in Russian, for the scope
of validation and historical results.

## Build

Run these commands from the project root. On Ubuntu / Kubuntu:

```bash
sudo apt update
sudo apt install build-essential cmake ninja-build git curl python3 \
    zlib1g-dev libunwind-dev libsnappy-dev liblz4-dev

# Download the official DynamoRIO binary package and build the client
./build.sh --dr-prebuilt
```

Other options:

```bash
# Use an existing DynamoRIO installation; specify an absolute path
./build.sh --dr /absolute/path/to/DynamoRIO

# Build DynamoRIO from source with the project patch, then build the client
./build.sh
```

The last option downloads source code and submodules and takes longer.
Building against the official binary package does not install the patch.

Outputs: `build/libavx2_to_avx1.so`, a configuration file next to the library,
the `build/a2a-run` wrapper, tests in `build/tests/`, and benchmarks in
`build/bench/`. To build only the client:

```bash
cmake -S . -B build-client -G Ninja \
    -DDynamoRIO_DIR=/absolute/path/to/DynamoRIO/cmake \
    -DA2A_BUILD_TESTS=OFF
cmake --build build-client --parallel
```

Local `prebuilt/` files are excluded from the source repository.
Distribute binary builds separately through Releases, with version details,
checksums, and dependency license information.

## Quick start

```bash
./build/a2a-run -- ./program arg1 arg2

# If the application refuses to start after checking CPU features
./build/a2a-run -cpuid_mode spoof -- ./program

# For calculations that require single-rounding FMA semantics
./build/a2a-run -fma_mode exact -- ./program
```

`build/a2a-run` is generated by the build script and uses the selected
DynamoRIO installation. For long-running or multithreaded workloads, you
can explicitly disable code cache resets. DynamoRIO options go **before**
`-c`; client options go **after** it:

```bash
DR="$PWD/third_party/DynamoRIO-Linux-11.3.0-1"
"$DR/bin64/drrun" -no_enable_reset \
    -c "$PWD/build/libavx2_to_avx1.so" -cpuid_mode native -- ./program
```

`scripts/a2a-run` is a separate, extended wrapper with DynamoRIO settings
and diagnostics. For a DynamoRIO source build, set the path explicitly:

```bash
A2A_DRRUN="$PWD/third_party/dynamorio-build/bin64/drrun" \
    scripts/a2a-run -cpuid_mode spoof -- ./program
```

## Main options

| Option | Default | Purpose |
|---|---|---|
| `-fma_mode fast\|exact` | `fast` | `fast`: multiply and add with two roundings; `exact`: software FMA, substantially slower |
| `-cpuid_mode native\|spoof\|mask\|auto` | `native` | Leave CPUID unchanged / report emulated extensions / limit features to Ivy Bridge / read per-process policy from a file |
| `-conf PATH` | Next to `.so` | Policy file for `auto` mode |
| `-liveness none\|scan\|abi` | `scan` | Treat all registers as live / analyze code / make additional SysV ABI assumptions |
| `-lookahead N` | `48` | Analysis budget beyond a block boundary; consider `0` for self-modifying code |
| `-verify` | Off | Check blocks for remaining recognized instructions unavailable on Ivy Bridge |
| `-trace_unhandled` | Off | Print unsupported instructions with addresses and bytes |
| `-unhandled pass\|abort\|ud2` | `pass` | Leave an unsupported instruction unchanged / terminate / insert `ud2` |
| `-stats` / `-profile` | Off | Translation / execution counters; profiling adds overhead |

Instruction translation works independently of CPUID. Use `spoof` for
application feature checks. In this mode, glibc receives a restricted
Ivy Bridge feature set by default and keeps its SSE/AVX paths. ADX is
translated but is not advertised through CPUID.

Example [per-process policy](avx2_to_avx1.conf):

```text
*          native
my-program spoof
```

```bash
./build/a2a-run -cpuid_mode auto -conf "$PWD/avx2_to_avx1.conf" -- ./my-program
```

`-liveness abi` can be incorrect for assembly with custom calling conventions
and some interprocedural optimizations. Start with the default `scan` mode.
For advanced options and optimization history, see
[ADVANCED.md](docs/ADVANCED.md), in Russian.

## Wine, Proton, and Steam

This integration is experimental and supports 64-bit code only. It requires
a patched DynamoRIO: start with `./build.sh`, then specify the real Wine loader:

```bash
A2A_REAL_WINE=/absolute/path/to/wine64 \
A2A_DRRUN="$PWD/third_party/dynamorio-build/bin64/drrun" \
    scripts/a2a-wine ./program.exe
```

The [Steam](docs/ADVANCED.md#steam) and
[PortProton](docs/ADVANCED.md#portproton--wine) examples, in Russian, depend on
launcher and container versions. Do not use `-unsafe_ignore_eflags` with Wine:
its code relies on preserved flags. The experimental `A2A_RSB=1` option is off
by default.

## Tests and diagnostics

Run the full differential suite on a host with AVX2, FMA3, BMI, and ADX:

```bash
./build.sh --dr-prebuilt --test
```

On Ivy Bridge, use an external reference, such as a separately installed
Intel SDE:

```bash
./build.sh --dr /absolute/path/to/DynamoRIO --test --ref "sde64 -hsw --"
```

The reference must support all tested extensions, including ADX;
choose a suitable mode for your SDE version.
Without a reference, you can run selected checks:

```bash
ctest --test-dir build -R '^cpuid_(spoof|mask)$' --output-on-failure
./build/a2a-run -verify -cpuid_mode mask -fma_mode exact -- \
    ./build/tests/t_main --vectors 2 > build/instruction-smoke.txt
```

The second command checks execution without comparing results against AVX2.
Differential tests run on an AVX2 host in GitHub Actions;
[see the current CI results](https://github.com/pirelli20062/IvyAVX2/actions/workflows/ci.yml).

Optional static ELF scanner:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-tools.txt
.venv/bin/python tools/avx2scan.py --no-deps ./build/libavx2_to_avx1.so
.venv/bin/python tools/avx2scan.py --no-deps ./program
```

On Ubuntu, creating a venv may require `python3-venv`. Without `--no-deps`,
the scanner invokes `ldd`; use that mode for trusted binaries.
Linear disassembly can produce false positives, and a clean scan does not
prove compatibility.

To record a diagnostic log:

```bash
A2A_DIAG=1 A2A_LOGDIR="$PWD/build/logs" \
    scripts/a2a-run -cpuid_mode spoof -- ./program
```

Logs include commands, paths, and part of the environment; review them
before publishing. When investigating a crash, compare DynamoRIO runs
without and with the client. To run microbenchmarks after building:

```bash
./build/bench/run_bench.sh "$DR/bin64/drrun" "$PWD/build/libavx2_to_avx1.so"
```

## Limitations

- `fast` FMA does not guarantee bit-for-bit agreement with hardware FMA.
- AVX-512/EVEX, SHA, RTM, RDSEED, GFNI, VAES, AVX-VNNI, and other extensions
  are not translated; see the [full list](docs/INSTRUCTIONS.md), in Russian.
- Gather restarts in full after a memory fault. A signal handler sees the
  original mask and destination instead of hardware gather's partial progress.
- Replacing `vmovntdqa ymm` with `vmovdqa` loses the WC-read hint.
- DynamoRIO and translation add time and memory overhead. There is no
  universal slowdown factor.
- JIT code, signals, custom ABIs, containers, and Wine require workload-specific
  testing. The client does not support 32-bit processes.

## Project layout and documentation

The detailed design, integration, and contributor documents linked below
are currently in Russian.

| Path | Contents |
|---|---|
| [src/](src/) | Instruction handlers, liveness analysis, temporary registers, software FMA |
| [tests/](tests/) | Generators, fuzzer, reference comparisons, signals, and threads |
| [bench/](bench/) | AVX1/AVX2 kernel variants and application-like workloads |
| [scripts/](scripts/) | DynamoRIO builds, Linux/Wine/Steam launchers, diagnostics |
| [patches/](patches/) | DynamoRIO 11.3 patches |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Validating changes and reporting bugs |
| [PROJECT_REVIEW.md](docs/PROJECT_REVIEW.md) | Project analysis and validation results |
| [PUBLISHING.md](docs/PUBLISHING.md) | Repository description, topics, and initial publication |
| [THIRD_PARTY.md](docs/THIRD_PARTY.md) | Third-party components and retained notices |

## License

Copyright © 2026 **pirelli20062**. Original project code is licensed under
**GNU GPL v3.0 only** — see [LICENSE](LICENSE) and [NOTICE](NOTICE).

You may use the program, fork it, modify it, and distribute it under GPLv3.
Copyright and license notices must be retained. Distributed modifications
must be identified, and the corresponding source must be made available
to recipients under GPLv3. Commercial use is also permitted.

Copyright in the original code remains with its author. The license does
not transfer it to users or fork owners; contributors retain copyright in
their own additions. DynamoRIO and other third-party components retain their
own licenses — see [THIRD_PARTY.md](docs/THIRD_PARTY.md).
