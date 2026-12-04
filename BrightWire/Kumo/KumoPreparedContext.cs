using System;
using System.Collections.Generic;
using BrightData;
using BrightData.LinearAlgebra;
using BrightWire.ExecutionGraph.Node.Transformer;

namespace BrightWire.Kumo;

/// <summary>A fitted estimator for already-prepared rows. Owns provider-resident column and
/// in-context attention keys and values. Dispose it after the last query batch.</summary>
public sealed class KumoPreparedContext : IDisposable
{
    readonly KumoTabularSmall _model;
    readonly LinearAlgebraProvider<float> _provider;
    readonly Dictionary<float[], IMatrix<float>> _parameters;
    readonly bool _ownsParameters;
    readonly (IMatrix<float> Key, IMatrix<float> Value)[,] _columns;
    readonly (IMatrix<float> Key, IMatrix<float> Value)[] _layers = new (IMatrix<float>, IMatrix<float>)[12];
    // Packed keys and values have consecutive inducing rows for each column in the group.
    internal int ColumnsPerGroup { get; }
    readonly object _sync = new();
    bool _disposed;
    internal bool[] Categories { get; }
    internal float[] Means { get; }

    internal KumoPreparedContext(KumoTabularSmall model, LinearAlgebraProvider<float> provider, bool[] categorical,
        float[] means, Dictionary<float[], IMatrix<float>>? parameters)
    {
        _model = model;
        _provider = provider;
        Categories = (bool[])categorical.Clone();
        Means = means;
        ColumnsPerGroup = provider is ITransformerKernels { Available: true } ? KumoTape.MaxColumnsPerGroup : 1;
        _columns = new (IMatrix<float>, IMatrix<float>)[4, (categorical.Length + ColumnsPerGroup - 1) / ColumnsPerGroup];
        _parameters = parameters ?? [];
        _ownsParameters = parameters == null;
    }

    internal KumoTape NewTape() => new(_provider, _parameters, false);

    static (IMatrix<float>, IMatrix<float>) Retain((KumoTensor Key, KumoTensor Value) memory)
    {
        var key = memory.Key.Value.Reshape(memory.Key.Value.RowCount, null);
        try {
            return (key, memory.Value.Value.Reshape(memory.Value.Value.RowCount, null));
        }
        catch {
            key.Dispose();
            throw;
        }
    }

    internal void SaveColumn(int stage, int column, (KumoTensor Key, KumoTensor Value) memory)
    {
        if (ColumnsPerGroup == 1) {
            _columns[stage, column] = Retain(memory);
            return;
        }
        int group = column / ColumnsPerGroup, offset = column % ColumnsPerGroup;
        ref var packed = ref _columns[stage, group];
        int rows = memory.Key.Rows;
        if (offset == 0) {
            uint total = checked((uint)(rows * Math.Min(ColumnsPerGroup, Categories.Length - column)));
            packed.Key = _provider.CreateMatrix(total, memory.Key.Value.ColumnCount, false);
            packed.Value = _provider.CreateMatrix(total, memory.Value.Value.ColumnCount, false);
        }
        _provider.TransferRowBlocks(memory.Key.Value, 0, rows, packed.Key, offset * rows, rows, rows, 1);
        _provider.TransferRowBlocks(memory.Value.Value, 0, rows, packed.Value, offset * rows, rows, rows, 1);
    }

    internal (IMatrix<float>, IMatrix<float>) ColumnGroup(int stage, int group) => _columns[stage, group];
    internal void SaveLayer(int layer, (KumoTensor, KumoTensor) memory) => _layers[layer] = Retain(memory);
    internal (IMatrix<float>, IMatrix<float>) Layer(int layer) => _layers[layer];

    /// <summary>Predict raw logits or quantiles for more rows under the fitted feature schema.</summary>
    public float[][] Predict(float[][] query)
    {
        CheckQuery(query);
        lock (_sync) {
            ObjectDisposedException.ThrowIf(_disposed, this);
            _provider.BindThread();
            var results = new float[query.Length][];
            int batch = QueryBatch;
            for (int first = 0; first < query.Length; first += batch) {
                var chunk = _model.Predict(this, query[first..Math.Min(query.Length, first + batch)]);
                chunk.CopyTo(results, first);
            }
            return results;
        }
    }

    /// <summary>As <see cref="Predict"/> for a regressor on a provider with the Kumo kernels, the quantiles left on the device: each
    /// row's negated when asked, sorted and written row after row into <paramref name="dest"/> from <paramref name="offset"/> floats on</summary>
    internal void PredictSorted(float[][] query, ITransformerKernels kernels, IDisposable dest, long offset, int quantiles, bool negate)
    {
        CheckQuery(query);
        lock (_sync) {
            ObjectDisposedException.ThrowIf(_disposed, this);
            _provider.BindThread();
            int batch = QueryBatch;
            for (int first = 0; first < query.Length; first += batch)
                _model.PredictSorted(this, query[first..Math.Min(query.Length, first + batch)], kernels, dest,
                    offset + (long)first * quantiles, quantiles, negate);
        }
    }

    void CheckQuery(float[][] query)
    {
        ArgumentNullException.ThrowIfNull(query);
        foreach (var row in query)
            if (row == null || row.Length != Categories.Length || Array.Exists(row, float.IsInfinity))
                throw new ArgumentException("Query rows must match the fitted features and contain finite values or NaN", nameof(query));
    }

    // Bound table encoder activations independently of the size of the query collection.
    int QueryBatch
    {
        get {
            int batch = Math.Max(1, 8192 / (Categories.Length + 4));
            if (ColumnsPerGroup > 1)
                batch = Math.Max(batch, Math.Min(1024, 131_072 / (Categories.Length + 4)));
            return batch;
        }
    }

    /// <inheritdoc />
    public void Dispose()
    {
        lock (_sync) {
            if (_disposed) return;
            _provider.BindThread();
            _disposed = true;
            foreach (var (k, v) in _columns) { k?.Dispose(); v?.Dispose(); }
            foreach (var (k, v) in _layers) { k?.Dispose(); v?.Dispose(); }
            Array.Clear(_columns);
            Array.Clear(_layers);
            if (_ownsParameters) {
                foreach (var matrix in _parameters.Values) matrix.Dispose();
                _parameters.Clear();
            }
        }
    }
}

public sealed partial class KumoTabularSmall
{
    /// <summary>Encode labeled context once for repeated raw predictions on this provider.
    /// Features and labels use the same prepared-estimator convention as Forward.</summary>
    public KumoPreparedContext PrepareContext(float[][] context, float[] labels, bool[] categorical)
        => PrepareContext(context, labels, categorical, null);

    internal KumoPreparedContext PrepareContext(float[][] context, float[] labels, bool[] categorical,
        Dictionary<float[], IMatrix<float>>? parameters)
    {
        ValidateEpisode(context, labels, [], categorical);
        _lap.BindThread();
        var cache = new KumoPreparedContext(this, _lap, categorical, ContextMeans(context, labels.Length, categorical.Length), parameters);
        try {
            using var tape = cache.NewTape();
            var x = Encode(tape, context, labels, categorical, cache.Means, cache, true);
            for (int i = 0; i < _layers.Length; i++) {
                var layer = _layers[i];
                using var local = cache.NewTape();
                cache.SaveLayer(i, layer.ProjectMemory(local, local.Borrow(x.Value)));
                if (i + 1 < _layers.Length)
                    x = ApplyCachedLayer(tape, cache, i, x);
            }
            return cache;
        }
        catch {
            cache.Dispose();
            throw;
        }
    }

    KumoTensor ApplyCachedLayer(KumoTape tape, KumoPreparedContext cache, int i, KumoTensor x)
    {
        var (key, value) = cache.Layer(i);
        var layer = _layers[i];
        int batch = Math.Max(1, 1_048_576 / (int)key.RowCount);
        var parts = new KumoTensor[(x.Rows - 1) / batch + 1];
        for (int start = 0; start < x.Rows; start += batch)
            parts[start / batch] = tape.Checkpoint((t, a) => layer.Attend(t, a[0], t.Borrow(key), t.Borrow(value)),
                tape.Rows(x, start, Math.Min(batch, x.Rows - start)));
        return tape.Pack(1, parts);
    }

    internal float[][] Predict(KumoPreparedContext cache, float[][] rows)
    {
        using var tape = cache.NewTape();
        var x = Encode(tape, rows, [], cache.Categories, cache.Means, cache);
        for (int i = 0; i < _layers.Length; i++) x = ApplyCachedLayer(tape, cache, i, x);
        var output = Head(tape, x);
        var data = TransformerMath.Read(output.Value.Segment);
        var results = new float[x.Rows][];
        for (int r = 0; r < results.Length; r++) {
            results[r] = new float[output.Cols];
            for (int c = 0; c < output.Cols; c++) results[r][c] = data[c * x.Rows + r];
        }
        return results;
    }

    // As Predict, the head's quantiles sorted where they are (KumoSortRows) instead of read back
    internal void PredictSorted(KumoPreparedContext cache, float[][] rows, ITransformerKernels kernels, IDisposable dest, long offset,
        int quantiles, bool negate)
    {
        using var tape = cache.NewTape();
        var x = Encode(tape, rows, [], cache.Categories, cache.Means, cache);
        for (int i = 0; i < _layers.Length; i++) x = ApplyCachedLayer(tape, cache, i, x);
        var output = Head(tape, x);
        if (output.Rows != x.Rows || output.Cols != quantiles)
            throw new InvalidOperationException($"The head gave {output.Rows} x {output.Cols} where {x.Rows} x {quantiles} quantiles belong");
        kernels.KumoSortRows(output.Value, x.Rows, quantiles, negate, dest, offset);
    }
}
