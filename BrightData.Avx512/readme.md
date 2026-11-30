# Bright Wire
http://www.jackdermody.net/brightwire
Copyright (c) 2016-2026 Jack Dermody - Open Source MIT License

# About
BrightData.Avx512 adds an AVX-512 linear algebra provider to Bright Data: matrix multiplication, the element wise
operations, the reductions and the activation functions on 512 bit vectors (`Vector512<float>` and the `Avx512F` intrinsics).

It needs a CPU with the AVX-512 instruction set (F, BW, CD, DQ and VL). `Avx512LinearAlgebraProvider.IsSupported`
tells whether the machine has it; the provider throws `PlatformNotSupportedException` when it does not.

```csharp
using var context = new BrightDataContext();
var lap = context.UseAvx512();

// threads used by the larger operations (default: every logical processor)
lap.MaxDegreeOfParallelism = 16;
```

Results are the same from run to run and do not depend on the number of threads. They can differ from the default
provider's in the last bits: sums are taken in a different order and multiply-adds are fused.
