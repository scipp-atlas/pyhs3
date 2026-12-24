# Benchmarks

`histfactory.py` measures how long pyhs3 takes to build, compile and evaluate a
HistFactory likelihood, following the protocol of
[#523](https://github.com/scipp-atlas/pyhs3/issues/523). Use it to compare a
change against `main`: run it on both checkouts with the same workspace and
compare the two result files.

This directory is not part of the package and is not measured by coverage.

## Running

The pixi `bench` environment has the optional extras, iminuit (for the fit) and
psutil (for the watchdog's memory reading). The harness also runs without them:
the fit is then skipped, and the watchdog reads memory with `ps`.

```bash
# A synthetic workspace: 5 channels x 10 bins x 4 samples, 10 normsys and
# 3 histosys parameters on every sample, staterror, and one shapesys per channel.
pixi run -e bench bench generate synth.json \
  --channels 5 --bins 10 --samples 4 --normsys 10 --histosys 3 --staterror --shapesys 1

# The protocol run: a child process with a fresh PyTensor compile directory,
# OMP_NUM_THREADS=1, and a watchdog on memory and wall time.
pixi run -e bench bench run synth.json --fit --out before.json

# ... switch to the other checkout, then:
pixi run -e bench bench run synth.json --fit --out after.json
pixi run -e bench bench compare before.json after.json
```

`run` takes any HS3 workspace; `--analysis` picks the analysis when the
workspace has more than one, and `--parameter-set` replaces its `init`. To build
a likelihood instead, pass `--likelihood` (and optionally `--domain`): analyses
exported by ROOT often fail pyhs3's HS3 section 2.7 check, because some of their
parameters are neither in a domain nor const in the parameter point.
`--max-rss-gib` and `--timeout-min` set the watchdog's limits; a run that hits
one is killed, and its result file keeps the phases that finished, with
`terminated` giving the reason. Large workspaces can take hours and tens of GiB
to compile with the C backend: raise the limits deliberately, on a machine that
has the memory.

To tell the costs of compiling apart, `--backend jax` transpiles the NLL to JAX
(needs `jax` installed), `--linker c` links the whole C function into one module
instead of one module per distinct op (pyhs3's default, `cvm`), and `--fuse`
keeps PyTensor's elementwise fusion. `run --compiledir DIR` uses and keeps `DIR`
instead of a fresh compile directory: a second run with the same `DIR` measures
a warm compile cache.

`measure` takes the same arguments as `run` but measures in the current process,
with PyTensor's configured compile directory. With a warm compile directory the
link time drops to loading the cached modules, so `measure` numbers are not
comparable with `run` numbers.

## Synthetic workspaces

`generate` writes a seeded HS3 v0.3 workspace through `pyhs3.from_hifa`, so its
objects are named as in any converted pyhf workspace and its analysis is
`synthetic`. `--pyhf-out` also writes the pyhf JSON it was converted from.

| Option                    | Meaning                                                                                                 |
| ------------------------- | ------------------------------------------------------------------------------------------------------- |
| `--channels`, `--bins`    | N channels of B bins                                                                                    |
| `--samples`               | S samples per channel                                                                                   |
| `--normfactors`           | unconstrained normalisations `mu` (the parameter of interest), `nf_1`, ...; `k` scales sample `k mod S` |
| `--normsys`, `--histosys` | nuisance parameters, each acting on every sample of every channel (`normsys x N x S` entries)           |
| `--staterror`             | one staterror per channel, on every sample                                                              |
| `--shapesys`              | number of samples per channel with their own shapesys                                                   |
| `--seed`                  | seed of the yields, variations and the Poisson toy used as observed data                                |

Scaling one option at a time shows how each cost grows with the number of
modifier entries.

## What the numbers mean

Times are wall-clock seconds unless the key ends in `_ms`.

| Key                                  | Meaning                                                                                                           |
| ------------------------------------ | ----------------------------------------------------------------------------------------------------------------- |
| `build_s`                            | `ws.model(analysis)`                                                                                              |
| `log_prob_s`                         | building `Model.log_prob`, the likelihood graph                                                                   |
| `gc_build_s`, `gc_build_collections` | time in, and number of, cyclic garbage collections during the two above                                           |
| `nodes`, `nodes_by_op`               | apply nodes of `log_prob` before any rewrite, in total and by op                                                  |
| `compile_s`                          | `Model.compile_nll()`: value and gradient, no on-disk cache                                                       |
| `backend`, `linker`, `fuse`          | how the NLL was compiled (see above)                                                                              |
| `rewrite_s`                          | the part of `compile_s` spent in PyTensor's graph rewrites                                                        |
| `link_s`                             | the part spent in the linker: generating, compiling and importing C modules                                       |
| `gc_compile_s`                       | cyclic garbage collection during `compile_s`                                                                      |
| `compiled_nodes`                     | apply nodes of the compiled function, after rewrites (C backend)                                                  |
| `first_value_and_grad_s`             | the first `value_and_grad` call, including any compilation deferred to it                                         |
| `free_parameters`                    | length of the parameter vector                                                                                    |
| `nll_at_initial`                     | the NLL at `CompiledNLL.initial`, to check that two runs evaluate the same likelihood                             |
| `value_ms`, `value_and_grad_ms`      | median over `--repeats` calls (default 20) of `CompiledNLL.value` and `value_and_grad`, each at a new point       |
| `peak_rss_mib`, `peak_rss_mib_after` | peak resident memory of the measuring process, overall and after each phase                                       |
| `fit`                                | with `--fit`: iminuit Migrad, strategy 0, analytic gradient, from `CompiledNLL.initial`; time, calls, result      |
| `modifier_entries`, `channels`       | size of the workspace: modifier entries by type over all samples, and HistFactory channels                        |
| `environment`                        | machine, CPU, Python, pyhs3, PyTensor, NumPy and iminuit versions, compiler, compile directory, `OMP_NUM_THREADS` |

`compile_s` minus `rewrite_s` and `link_s` is the construction of the gradient
graph and of PyTensor's function graph.

## Protocol

- Public workspaces or synthetic ones only, so that results can be shared.
- `run`, not `measure`: a cold compile directory per run and one thread.
- Record the machine; compare results only from the same machine.
- Check that `nll_at_initial` agrees between the two results before reading the
  ratios.
- Do not quote the numbers in the documentation; put them in the issue or pull
  request.
