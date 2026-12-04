# BrightWire memory ownership audit

The review covered 634 C# files and both CUDA kernel sources. All 12 projects in the solution were built. The separate `BrightData.Table` project received source review only. It targets .NET 7 and references the current .NET 10 BrightData project.

The initial ownership analyzer scan raised 251 distinct diagnostics across 61 files. The review traced allocations to their owners, including transfers to tensor scopes, views of shared storage, asynchronous iterators, CUDA pools and native handles. The diagnostics count includes legitimate ownership transfers. Manual review also covered kernel dispatch failure and code the analyzers cannot model.

## Findings and fixes

| Area | Finding | Correction |
| --- | --- | --- |
| CUDA scalar distances | Each Euclidean or Manhattan distance call left behind a device scratch block. | Both paths return the block to the pool. A regression test checks reuse of the same device address. |
| Shared tensor storage | Repeated disposal of a tensor could decrement its segment twice and invalidate another live view. A tensor disposed from a nested scope could remain registered in its original scope. | Each tensor unregisters from its own scope and releases its reference once. CUDA offsets distinguish borrowed storage from explicitly retained storage. |
| CUDA rows and reductions | Materializing read-only rows could abandon allocations. A single-row softmax derivative could be returned after its storage was released. Two rectangular operations used the wrong dimension for GPU memory. | Temporary rows are disposed, derivative rows retain their backing block, matrix-vector products allocate one output per matrix row, and 4D column sums accumulate into a depth-sized buffer. |
| CUDA dispatch and shutdown | Partial uploads, reductions, matrix assembly and kernel setup could leave device blocks or host pins behind. Multiple provider wrappers could destroy their shared context while a sibling still used it. Stream copies could outlive a pinned host buffer. | Error paths release acquired resources. The last wrapper releases the shared context, shutdown binds its CUDA context, and stream copies finish before the host buffer is released. |
| Graph execution and training | Stopping iteration could bypass scope cleanup. Training histories held backward-pass resources. Named memory slots could refer to a matrix whose batch had already ended. | Iterator cleanup runs on early exit. Training histories dispose their backward passes. Each named slot retains a storage reference and returns a scoped view, so clearing or replacing a slot preserves live readers. |
| Kumo | A failed operation could leave an output matrix in the provider scope beyond the life of its tape. | The tape takes ownership before dispatch for activations, projections and attention. Prepared contexts retain reusable matrices until disposal. |
| Tables, vector indexes and tools | Partial table reads and writes could abandon buffers, streams, or earlier result tables. Projection indexes omitted owned resources. Invalid storage files could leave file handles open. | Failure paths release partial results and respect caller-owned streams. Indexes release subsidiary storage and projection weights. Examples and benchmarks dispose their providers and other owned resources. |

## Verification

The solution build completed with zero warnings and errors. The BrightData suite passed all 884 tests and the BrightWire suite passed all 256, with zero skipped. Regression cases cover scratch reuse, shared views and provider wrappers, streamed copies, rectangular CUDA inputs, failed table loads, early iterator disposal and named graph memory.

NVIDIA Compute Sanitizer ran with full leak checking on an RTX 4090. Preparing a Kumo context and predicting, and a separate training step, each finished with **zero device errors and zero bytes leaked in zero allocations**. Both used eight context rows, four query rows and three numeric features.

Five predictions reused one prepared context, and five updates reused one trainer, on each provider. The following counts were identical on every repetition of their respective operation.

| Provider | Scoped resources after each prediction | Scoped resources after each training step | Live device blocks after each prediction / step |
| --- | ---: | ---: | ---: |
| CUDA | 350 | 318 | 350 / 319 |
| AVX-512 | 365 | 317 | — |

Disposing the prepared context and trainer returned both scope counts to zero. CUDA retained one provider-owned device block at that point. Disposing the provider returned its live device block count to zero.

The CUDA pool also caches freed allocations by exact byte size until provider shutdown. Varying workload shapes can increase reserved VRAM. The repeat check measured live objects at fixed shapes. Peak host RAM, peak VRAM on the 2,000/1,600/500 workload, and behavior under prolonged contention or forced driver failure were outside the runtime checks.
