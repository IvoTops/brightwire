# Native TabM optimizers

`TabMOptimizer.Attach` adds an explicit choice between AdamW and Muon with auxiliary AdamW. Leaving it unattached preserves the existing factory optimizer, including Adam. This repository previously had native Adam, not a PyTorch/AdamW training pipeline. The implementation targets BrightWire 4.0.0 / .NET 10; validation used SDK 11.0.100 and runtime .NET 10.0.15.

## Reference and numerical conventions

The native port follows `SingleDeviceMuonWithAuxAdam`, `muon_update`, `adam_update`, and the five-step Newton–Schulz iteration in [KellerJordan/Muon at f98f1cacc0263b04290753e32be8d498c1efc806](https://github.com/KellerJordan/Muon/blob/f98f1cacc0263b04290753e32be8d498c1efc806/muon.py). The revision and adaptations are recorded in `BrightWire/ThirdParty/Muon/upstream.json`; its MIT license is included in source and the NuGet package.

This is the native C# adaptation authorized for this repository, not a call to the upstream Python class. It uses FP32 provider operations, rather than upstream's BF16 cast. Its reference-vector tests check the equations in FP32, not bitwise equivalence to PyTorch BF16. BrightWire's matrices are input-by-output; the aspect-ratio correction is therefore `sqrt(max(1, columns / rows))`. The existing error signals are positive descent directions, so updates are added. Existing per-member loss reduction, gradient accumulation, inference averaging, and clipping units are unchanged. Neither the old nor new native TabM path has automatic mixed precision or a gradient scaler.

The [Yandex integration example](https://github.com/yandex-research/tabular-dl-optimizers) informed the group policy, but its undefined momentum/decay variables and `nn.Linear` filter are not copied. The port explicitly configures momentum and both decay values and recognizes native BatchEnsemble parts by their owning class and matrix identity.

## Opt in

Build the usual TabM graph, including `ErrorMetric.PerMember` and `AddBackpropagation`, then attach:

```csharp
using BrightWire.ExecutionGraph.GradientDescent;

var optimizer = TabMOptimizer.Attach(engine, new TabMOptimizerOptions {
    Mode = TabMOptimizerMode.Muon, // AdamW for the comparison run
    MuonLearningRate = 0.02f,
    MuonWeightDecay = 0.0f,
    MuonMomentum = 0.95f,
    AdamWLearningRate = 0.003f,
    AdamWWeightDecay = 0.0f,
    AdamWBeta1 = 0.9f,
    AdamWBeta2 = 0.999f,
    AdamWEpsilon = 1e-8f
}, Console.WriteLine);
```

These are example settings, not transferable optimal rates (the betas and epsilon here are PyTorch's AdamW ones, which the pilot below used). Unset options take upstream's `SingleDeviceMuonWithAuxAdam` defaults: Muon lr 0.02, momentum 0.95, decay 0; auxiliary Adam lr 3e-4, betas (0.9, 0.95), eps 1e-10, decay 0. Tune the Muon and auxiliary AdamW rates and decays separately. The AdamW-only mode uses the AdamW settings for all parameters. Set a positive `engine.LearningContext.LearningRate` before attachment. The existing learning-rate schedule scales both independent base rates by `current engine rate / engine rate at attachment`; an engine rate of 1 at attachment makes subsequent scheduled rates simple multipliers. There is no implicit transfer from the old Adam learning rate.

When building a fresh graph for these modes, setting `graph.CurrentPropertySet.TemplateGradientDescentDescriptor = null` **before** constructing the layers avoids allocating unused legacy adaptive optimizer caches. Do not change the existing Adam setup for an unattached comparison.

## Groups and validation

| Parameter role | Muon mode | Weight decay |
|---|---|---|
| Shared `BatchEnsembleFeedForward.Weight`, both dimensions > 1 | Muon | `MuonWeightDecay` |
| Degenerate shared weight with a dimension of 1 | Auxiliary AdamW | `AdamWWeightDecay` |
| `EnsembleLinear.Weight` output heads | Auxiliary AdamW | `AdamWWeightDecay` |
| Member input/output scales and all biases | Auxiliary AdamW | Zero |
| All piecewise-linear embedding parameters | Auxiliary AdamW | Zero |
| Layer-normalization gain and bias | Auxiliary AdamW | Zero |
| Plain `FeedForward` weight, both dimensions > 1, with a trainable node after it | Muon | `MuonWeightDecay` |
| Plain `FeedForward` weight of the output layer (no trainable node after it) | Auxiliary AdamW | `AdamWWeightDecay` |
| Plain `FeedForward` bias (gradient = the column sums of the rows' error signal) | Auxiliary AdamW | Zero |

Every registered parameter is assigned once. Registration checks each composite node's complete parts list, duplicate names, duplicate tensor segments, and duplicate error destinations. An unknown trainable node is rejected rather than silently left on another optimizer; layers derived from `FeedForward` (drop connect) count as unknown. This API supports the native TabM graph with optional native embeddings/normalization, and plain feed forward networks, not arbitrary BrightWire architectures. Muon fails at attachment if it has no eligible unfrozen backbone weights. A network that feeds a constant 1 into a layer (a bias kept as a weight row) has that row inside the Muon matrix.

Parameters are ordered by ordinal name; unnamed nodes get names from deterministic graph traversal, never random IDs. `Parameters` exposes the manifest. The logger prints every name, role, group, shape, scalar count and frozen status, followed by totals. Gradients from unregistered parameters or mismatched shapes fail before updates. Frozen or disconnected parameters receive no moment update or decay, preserving native freezing semantics; upstream instead supplies zero gradients for missing gradients.

The update sequence is backward (including deferred backward), aggregate gradients, validate shapes/finiteness, clip, prepare optimizer updates, commit. Non-finite gradients or computed values reject the step before weights or moments are committed. The legacy unattached optimizer path remains in place.

A rejected step throws `ArithmeticException` out of `Train`. The training engine then disposes the batch, releases its scopes and breaks the epoch off: the epoch count and learning rate go back to what they were before it started, and the context is between epochs, so a checkpoint can be saved or loaded and training can go on. Batches applied before the rejected one stay applied.

A step makes no copies on the CPU provider. Gradients and parameters are read and written in their own memory; the new moments go into a second buffer per parameter and are swapped in once the whole step has been checked. Muon's blend is written straight into the matrix it orthogonalises. A tall matrix is iterated on its own side (`XᵀX`), so no transposes are made. The element-wise passes (momentum, blend, AdamW, decay, finiteness checks, bias column sums) run on AVX-512 vectors, then AVX2 for what is left, then one value at a time. The element-wise ones give the same values on every path.

## Checkpoints and resume

Between completed epochs:

```csharp
using (var file = File.Create("tabm-checkpoint.json"))
    optimizer.SaveCheckpoint(file);

// Recreate the same graph, preprocessing/bins, frozen configuration and optimizer options.
using (var file = File.OpenRead("tabm-checkpoint.json"))
    resumedOptimizer.LoadCheckpoint(file);
```

The versioned checkpoint saves all registered weights, first/second moments or Muon momentum, per-parameter update counters, completed batch count, epoch, batch size, clipping threshold, base/current learning rates and future scheduled rates. Loading validates the whole checkpoint's revision, settings, names, roles, groups, shapes, frozen flags, counters and finite values before modifying the model. The optimizer checkpoint complements the existing graph serialization; it does not reconstruct architecture, embedding bins or preprocessing.

The caller still owns data position and random state. For deterministic epoch-boundary replay, the comparison resets `context.Random` to `seed * 10000 + epoch` before each epoch, and resumes with the saved epoch. Existing dropout uses an unseeded OS random generator, so exact stochastic replay with nonzero dropout is not promised. The comparison uses zero dropout in both modes. Normal dropout behavior itself is unchanged.

## Reproduce the comparison

From the repository root in PowerShell:

```powershell
dotnet build ExampleCode/ExampleCode.csproj -c Release --no-restore '-p:DocumentationFile=' -p:GenerateDocumentationFile=false
$env:DOTNET_TieredCompilation = '0'
dotnet ExampleCode/bin/Release/net10.0/ExampleCode.dll tabm-optimizers ExampleCode/Results/tabm-optimizers-house-price.json Benchmarks/Data/house-price.dat
```

The documentation overrides avoid existing project-specific absolute XML output paths. Omit the final data path to use the built-in synthetic regression task. The table loader accepts native BrightData tables with a numeric `price` or `SalePrice` target. It selects numeric predictors other than `id`; this pilot does not encode categorical columns.

The bundled table has 545 rows and five selected features: area, bedrooms, bathrooms, stories, parking. A fixed split uses 340 training, 102 tuning and 103 held-out validation rows. Feature/target standardization and embedding quantiles are fitted on training rows only. The model has 4 members, PLE width 2, hidden widths [16,16], batch size 64, clipping norm 1 and no dropout. The report retains the data hash, exact row indices, initial-weight hashes, settings, parameter manifests and timing samples.

Both modes receive 16 tuning trials of 12 epochs on seed 7. AdamW searches learning rates [0.0003, 0.001, 0.003, 0.01] and decay [0, 0.001, 0.01, 0.1]. Muon independently searches its rate [0.003, 0.02], auxiliary rate [0.001, 0.003], Muon decay [0, 0.01] and auxiliary decay [0, 0.01]. The selected settings are evaluated for 30 epochs with seeds 7, 19 and 43 on the held-out split. Both rates are scaled by 0.3 after two thirds of the epochs. Initial weights and splits are checked for equality between modes. Five identical reruns per seed must produce the same MSE; timing uses each seed's median, then the mean across seeds. Warmups precede measurement, and mode order alternates. Timing excludes preprocessing, construction and validation.

### Measured pilot on 2026-12-02

Release, .NET 10.0.15, Windows x64, managed FP32 CPU provider with one worker and tiered compilation disabled:

| Mode | Mean held-out MSE ± sample SD | Mean training time (30 epochs) |
|---|---:|---:|
| AdamW | 0.39634 ± 0.01337 | 25.57 ms |
| Muon + auxiliary AdamW | 0.38067 ± 0.01334 | 33.43 ms |

MSE is in training-standardized target units. Selected AdamW: LR 0.01, decay 0. Selected Muon: LR 0.02, auxiliary LR 0.003, both decays 0. Muon had about 4.0% lower mean validation MSE and took about 30.7% longer in this pilot. This small, fixed-split evaluation does not establish a general improvement; the runs are short and the best rates lie at search boundaries. It does not measure a production workload, CUDA or mixed precision. The full machine-readable results are in `Results/tabm-optimizers-house-price.json`.

The measured Muon graph has 13 parameter tensors / 906 scalars: 2 shared matrices / 416 scalars on Muon, 1 output-head matrix / 64 scalars on auxiliary AdamW with decay, and 10 tensors / 426 scalars on auxiliary AdamW without decay. AdamW-only has 480 decay-eligible and 426 no-decay scalars.

## Checks

`dotnet test BrightWire.UnitTests/BrightWire.UnitTests.csproj --no-restore` passed 192 tests on 2026-12-02 after the audit fixes, with one pre-existing CUDA-only test skipped. The optimizer checks cover the vector kernels against plain loops (every length that leaves values to the AVX2 pass and the tail, non-finite values in each pass), tall against wide Newton–Schulz, a rejected step inside `Train` leaving the engine between epochs, plain feed forward networks in both modes, and semantic grouping/completeness/order, one real training step for both modes, finite gradients/updates, inference shape, exact resumed next updates and scheduling, post-backward clipping reaching both groups, deferred backpropagation, frozen parameters, duplicate/empty/unsupported groups, non-finite-step rejection, incompatible checkpoints, AdamW bias correction/decoupled decay, and tall/wide Muon reference vectors with momentum and zero gradients. Release example compilation also passed with zero warnings and errors.
