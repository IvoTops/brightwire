using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using BrightData.Cuda.CudaToolkit;
using BrightData.Cuda.CudaToolkit.Types;
using BrightData.Cuda.Helper;
using BrightData.LinearAlgebra;

namespace BrightData.Cuda;

public unsafe partial class CudaProvider
{
    readonly object _transformerLock = new();
    Dictionary<string, CuFunction>? _transformerFunctions;

    // Lazy loading keeps custom kernel paths and drivers with older PTX support usable.
    // The CUDA context owns the module and unloads it on destruction.
    internal bool TransformerKernelsAvailable
    {
        get {
            lock (_transformerLock) {
                if (_transformerFunctions != null) return _transformerFunctions.Count != 0;
                using var stream = typeof(CudaProvider).Assembly.GetManifestResourceStream("BrightData.Cuda.transformer.ptx")!;
                var image = new byte[stream.Length + 1];
                stream.ReadExactly(image.AsSpan(0, image.Length - 1));
                var module = new CuModule();
                var status = DriverApiNativeMethods.ModuleManagement.cuModuleLoadData(ref module, image);
                if (status == CuResult.UnsupportedPtxVersion || status == CuResult.ErrorNoBinaryForGpu) {
                    _transformerFunctions = [];
                    return false;
                }
                status.CheckResult();
                try {
                    var functions = new Dictionary<string, CuFunction>();
                    foreach (var name in new[] { "RowBlocks", "Gelu", "Rotary", "Rms", "RmsBack", "RmsGain",
                        "ScaleHeads", "HeadScaleGrad", "Fourier", "FourierBack", "AttentionSoftmax", "AttentionPointers",
                        "KumoMap", "KumoSortRows", "KumoTrimmedMean", "KumoCellInputs" }) {
                        var fn = new CuFunction();
                        DriverApiNativeMethods.ModuleManagement.cuModuleGetFunction(ref fn, module, name).CheckResult();
                        functions.Add(name, fn);
                    }
                    _transformerFunctions = functions;
                    return true;
                }
                catch {
                    DriverApiNativeMethods.ModuleManagement.cuModuleUnload(module);
                    throw;
                }
            }
        }
    }

    internal void RunTransformer(string name, int work, bool reduction, params object[] args)
    {
        int blocks = reduction ? work : (work - 1) / 128 + 1;
        KernelModule.CreateExecution(_transformerFunctions![name], blocks, 128).Run(_defaultStream, 0, args);
    }

    // Host to device copies in the default stream's order. A synchronous copy from pageable memory first waits for every queued
    // kernel, so the device idled while the host queued the next ones; these values go through a pinned staging buffer instead
    // and the host goes on at once. The buffer fills from the start; when the next copy does not fit, the stream is drained
    // (every staged copy has then run) and it starts over.
    const long StagingBytes = 64L << 20;
    readonly object _stagingLock = new();
    IntPtr _staging;
    long _stagingUsed;

    internal void CopyToDeviceInOrder(CuDevicePtr target, ReadOnlySpan<float> values)
    {
        if (values.IsEmpty) return;
        long bytes = (long)values.Length * sizeof(float);
        lock (_stagingLock) {
            if (bytes > StagingBytes) {
                fixed (float* p = values)
                    DriverApiNativeMethods.SynchronousMemcpyV2.cuMemcpyHtoD_v2(target, (IntPtr)p, DeviceMemoryBlockBase.Bytes(values.Length)).CheckResult();
                return;
            }
            if (_staging == IntPtr.Zero)
                DriverApiNativeMethods.MemoryManagement.cuMemAllocHost_v2(ref _staging, new SizeT((ulong)StagingBytes)).CheckResult();
            if (_stagingUsed + bytes > StagingBytes) {
                DriverApiNativeMethods.Streams.cuStreamSynchronize(_defaultStream).CheckResult();
                _stagingUsed = 0;
            }
            var source = (float*)((byte*)_staging + _stagingUsed);
            values.CopyTo(new Span<float>(source, values.Length));
            DriverApiNativeMethods.AsynchronousMemcpyV2.cuMemcpyHtoDAsync_v2(target, (IntPtr)source, DeviceMemoryBlockBase.Bytes(values.Length), _defaultStream).CheckResult();
            _stagingUsed += (bytes + 255) & ~255L;
        }
    }

    // called from Dispose with the context pushed, before the stream goes
    void FreeStaging()
    {
        lock (_stagingLock) {
            if (_staging == IntPtr.Zero) return;
            DriverApiNativeMethods.Streams.cuStreamSynchronize(_defaultStream);
            DriverApiNativeMethods.MemoryManagement.cuMemFreeHost(_staging);
            _staging = IntPtr.Zero;
            _stagingUsed = 0;
        }
    }
}

public unsafe partial class CudaLinearAlgebraProvider : ITransformerKernels
{
    bool ITransformerKernels.Available => Provider.TransformerKernelsAvailable;
    static CuDevicePtr Ptr(IMatrix<float>? m) => m == null ? new CuDevicePtr(0) : m.Segment.GetDevicePointer();
    static int Size(IMatrix<float> m) => checked((int)m.Segment.Size);

    void ITransformerKernels.Gelu(IMatrix<float> x, IMatrix<float>? dy, IMatrix<float> result)
        => Provider.RunTransformer("Gelu", Size(x), false, Ptr(x), Ptr(dy), Ptr(result), Size(x));

    void ITransformerKernels.Rotary(IMatrix<float> x, IMatrix<float> freq, int positions, int direction, IMatrix<float> result)
        => Provider.RunTransformer("Rotary", Size(x) / 2, false, Ptr(x), Ptr(freq), Ptr(result), x.RowCount,
            freq.Segment.Size, Size(x), positions, direction);

    void ITransformerKernels.Rms(IMatrix<float> x, int width, IMatrix<float>? gain, IMatrix<float> inv, IMatrix<float> result)
        => Provider.RunTransformer("Rms", Size(inv), false, Ptr(x), Ptr(gain), Ptr(inv), Ptr(result), x.RowCount, width, inv.ColumnCount);

    void ITransformerKernels.RmsBackward(IMatrix<float> x, int width, IMatrix<float>? gain, IMatrix<float> inv,
        IMatrix<float> dy, IMatrix<float> dx, IMatrix<float>? dg)
    {
        Provider.RunTransformer("RmsBack", Size(inv), false, Ptr(x), Ptr(gain), Ptr(inv), Ptr(dy), Ptr(dx), x.RowCount, width, inv.ColumnCount);
        if (dg != null) Provider.RunTransformer("RmsGain", (int)x.ColumnCount, true, Ptr(x), Ptr(inv), Ptr(dy), Ptr(dg), x.RowCount, width);
    }

    void ITransformerKernels.ScaleQueries(IMatrix<float> x, IMatrix<float> scale, IMatrix<float>? gate, float length, IMatrix<float> result)
        => Provider.RunTransformer("ScaleHeads", Size(x), false, Ptr(x), Ptr(scale), Ptr(gate), Ptr(null), Ptr(result), Ptr(null),
            x.RowCount, scale.ColumnCount, x.ColumnCount / scale.ColumnCount, length);

    void ITransformerKernels.ScaleQueriesBackward(IMatrix<float> x, IMatrix<float> scale, IMatrix<float>? gate, float length,
        IMatrix<float> dy, IMatrix<float> dx, IMatrix<float> da, IMatrix<float>? dg)
    {
        uint heads = scale.ColumnCount, width = x.ColumnCount / heads;
        Provider.RunTransformer("ScaleHeads", Size(x), false, Ptr(x), Ptr(scale), Ptr(gate), Ptr(dy), Ptr(dx), Ptr(dg),
            x.RowCount, heads, width, length);
        Provider.RunTransformer("HeadScaleGrad", (int)heads, true, Ptr(x), Ptr(gate), Ptr(dy), Ptr(da), x.RowCount, heads, width, length);
    }

    void ITransformerKernels.Fourier(IMatrix<float> x, IMatrix<float> freq, int group, IMatrix<float> result)
        => Provider.RunTransformer("Fourier", checked((int)x.RowCount * 32), false, Ptr(x), Ptr(freq), Ptr(result), x.RowCount, group);

    void ITransformerKernels.FourierBackward(IMatrix<float> x, IMatrix<float> output, IMatrix<float> dy, int group, IMatrix<float> df)
        => Provider.RunTransformer("FourierBack", 32, true, Ptr(x), Ptr(output), Ptr(dy), Ptr(df), x.RowCount, group);

    // Every head is one column slab in each input. Table rows are independent groups
    // within that slab. Packed scores are [key, query, group, head], fastest index first.
    readonly record struct Slab(CuDevicePtr Pointer, int Leading, int GroupStride, int HeadStride);
    static Slab Channels(IMatrix<float> x, int groups, int width)
        => new(Ptr(x), (int)x.RowCount, (int)x.RowCount / groups, checked((int)x.RowCount * width));
    static Slab Scores(IMatrix<float> scores, int queries, int groups)
        => new(Ptr(scores), (int)scores.RowCount, checked((int)scores.RowCount * queries), checked((int)scores.RowCount * queries * groups));

    void Product(int groups, int heads, int m, int n, int k, Slab a, bool transposeA, Slab b, bool transposeB, Slab c)
    {
        float alpha = 1, beta = 0;
        var opA = transposeA ? Operation.Transpose : Operation.NonTranspose;
        var opB = transposeB ? Operation.Transpose : Operation.NonTranspose;
        int count = checked(groups * heads);
        if (groups == 1 || heads == 1) {
            CudaBlasNativeMethods.cublasSgemmStridedBatched(Provider.Blas, opA, opB, m, n, k, ref alpha,
                a.Pointer, a.Leading, groups == 1 ? a.HeadStride : a.GroupStride,
                b.Pointer, b.Leading, groups == 1 ? b.HeadStride : b.GroupStride, ref beta,
                c.Pointer, c.Leading, groups == 1 ? c.HeadStride : c.GroupStride, count).CheckResult();
            return;
        }
        int arrayBytes = checked(count * sizeof(ulong));
        using var pointers = Provider.Allocate(checked((uint)(3L * arrayBytes / sizeof(float))));
        var first = pointers.DevicePointer;
        Provider.RunTransformer("AttentionPointers", count, false, first, groups, count,
            a.Pointer, a.GroupStride, a.HeadStride, b.Pointer, b.GroupStride, b.HeadStride,
            c.Pointer, c.GroupStride, c.HeadStride);
        CudaBlasNativeMethods.cublasSgemmBatched(Provider.Blas, opA, opB, m, n, k, ref alpha,
            first, a.Leading, first + (uint)arrayBytes, b.Leading, ref beta,
            first + 2u * (uint)arrayBytes, c.Leading, count).CheckResult();
    }

    void ITransformerKernels.Attention(IMatrix<float> q, IMatrix<float> k, IMatrix<float> v, int groups, int heads,
        IMatrix<float> probabilities, IMatrix<float> result)
    {
        int nq = (int)q.RowCount / groups, nk = (int)k.RowCount / groups, dim = (int)q.ColumnCount / heads;
        var w = Scores(probabilities, nq, groups);
        Product(groups, heads, nk, nq, dim, Channels(k, groups, dim), false, Channels(q, groups, dim), true, w);
        Provider.RunTransformer("AttentionSoftmax", (int)probabilities.ColumnCount, true, Ptr(probabilities), Ptr(null), nk, 1f / MathF.Sqrt(dim));
        Product(groups, heads, nq, dim, nk, w, true, Channels(v, groups, dim), false, Channels(result, groups, dim));
    }

    void ITransformerKernels.AttentionBackward(IMatrix<float> q, IMatrix<float> k, IMatrix<float> v, int groups, int heads,
        IMatrix<float> probabilities, IMatrix<float> dy, IMatrix<float> dq, IMatrix<float> dk, IMatrix<float> dv)
    {
        int nq = (int)q.RowCount / groups, nk = (int)k.RowCount / groups, dim = (int)q.ColumnCount / heads;
        var w = Scores(probabilities, nq, groups);
        var error = Channels(dy, groups, dim);
        Product(groups, heads, nk, dim, nq, w, false, error, false, Channels(dv, groups, dim));
        using var scoreError = CreateMatrix(probabilities.RowCount, probabilities.ColumnCount, false);
        var ds = Scores(scoreError, nq, groups);
        Product(groups, heads, nk, nq, dim, Channels(v, groups, dim), false, error, true, ds);
        Provider.RunTransformer("AttentionSoftmax", (int)probabilities.ColumnCount, true, Ptr(scoreError), Ptr(probabilities), nk, 1f / MathF.Sqrt(dim));
        Product(groups, heads, nq, dim, nk, ds, true, Channels(k, groups, dim), false, Channels(dq, groups, dim));
        Product(groups, heads, nk, dim, nq, ds, false, Channels(q, groups, dim), false, Channels(dk, groups, dim));
    }

    void ITransformerKernels.Upload(IMatrix<float> target, ReadOnlySpan<float> values)
    {
        DeviceMemoryBlockBase.CheckSpanCopy(target.Segment.Size, 0, values.Length);
        Provider.CopyToDeviceInOrder(Ptr(target), values);
    }

    void ITransformerKernels.KumoCellInputs(IMatrix<float> source, IMatrix<float> numericFrequency, IMatrix<float> categoryFrequency,
        int numericBlock, int categoryBlock, int missingColumn, IMatrix<float> input)
    {
        int cells = (int)source.RowCount, width = (int)input.ColumnCount;
        if (source.ColumnCount != 6 || input.RowCount != source.RowCount) throw new ArgumentException("Incorrect cell input shapes");
        int size = checked(cells * width);
        if (size == 0) return;
        Provider.RunTransformer("KumoCellInputs", size, false, Ptr(source), cells, Ptr(numericFrequency), Ptr(categoryFrequency),
            numericBlock, categoryBlock, missingColumn, width, Ptr(input));
    }

    // KumoTablePredictor's buffers are this provider's blocks; doubles take two floats each
    static CuDevicePtr Device(IDisposable block) => ((IDeviceMemoryPtr)block).DevicePointer;

    IDisposable ITransformerKernels.KumoUpload(ReadOnlySpan<double> values)
    {
        var block = Provider.Allocate(checked((uint)Math.Max(2L, 2L * values.Length)));
        try {
            block.CopyToDevice(MemoryMarshal.Cast<double, float>(values), 0);
            return block;
        }
        catch {
            block.Dispose();
            throw;
        }
    }

    IDisposable ITransformerKernels.KumoAllocate(long floats) => Provider.Allocate(checked((uint)Math.Max(1L, floats)));

    float[] ITransformerKernels.KumoMap(IDisposable columns, int rows, IDisposable parameters, int features)
    {
        int size = checked(rows * features);
        var ret = new float[size];
        if (size == 0) return ret;
        using var output = Provider.Allocate((uint)size);
        Provider.RunTransformer("KumoMap", size, false, Device(columns), rows, Device(parameters), features, output.DevicePointer);
        output.CopyToHost(ret);
        return ret;
    }

    void ITransformerKernels.KumoSortRows(IMatrix<float> output, int rows, int quantiles, bool negate, IDisposable dest, long offset)
    {
        if (quantiles > 1024) throw new ArgumentOutOfRangeException(nameof(quantiles), quantiles, "At most 1024 quantiles a row");
        if (rows == 0) return;
        Provider.RunTransformer("KumoSortRows", rows, true, Ptr(output), rows, quantiles, negate ? 1 : 0,
            Device(dest) + DeviceMemoryBlockBase.Bytes(offset));
    }

    double[] ITransformerKernels.KumoTrimmedMean(IDisposable sorted, int rows, int quantiles, int members, int trim, double mean, double std)
    {
        if (members > 64) throw new ArgumentOutOfRangeException(nameof(members), members, "At most 64 estimators");
        int size = checked(rows * quantiles);
        var ret = new double[size];
        if (size == 0) return ret;
        using var result = Provider.Allocate(checked((uint)(2L * size)));
        Provider.RunTransformer("KumoTrimmedMean", size, false, Device(sorted), rows, quantiles, members, trim, mean, std, result.DevicePointer);
        fixed (double* p = ret)
            DriverApiNativeMethods.SynchronousMemcpyV2.cuMemcpyDtoH_v2((IntPtr)p, result.DevicePointer, DeviceMemoryBlockBase.Bytes(2L * size)).CheckResult();
        return ret;
    }
}
