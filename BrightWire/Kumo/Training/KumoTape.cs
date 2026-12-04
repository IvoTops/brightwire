using System;
using System.Collections.Generic;
using BrightData;
using BrightData.LinearAlgebra;
using BrightWire.ExecutionGraph.Node.Transformer;

namespace BrightWire.Kumo;

/// <summary>A matrix and its accumulated derivative for one labeled episode.</summary>
internal sealed class KumoTensor(IMatrix<float> value, Action<IMatrix<float>>? backward, bool ownsValue) : IDisposable
{
    internal IMatrix<float> Value => value;
    internal int Rows => (int)value.RowCount;
    internal int Cols => (int)value.ColumnCount;
    internal IMatrix<float>? Gradient { get; private set; }
    internal void Accumulate(IMatrix<float> delta)
    {
        if (Gradient == null) Gradient = delta.Clone();
        else Gradient.AddInPlace(delta);
    }
    internal IMatrix<float> GradientBuffer() => Gradient ??= value.LinearAlgebraProvider.CreateMatrix(value.RowCount, value.ColumnCount, true);
    internal bool RetainGradient { get; set; }
    internal void Propagate()
    {
        if (Gradient != null) backward?.Invoke(Gradient);
    }
    public void Dispose()
    {
        Gradient?.Dispose();
        if (ownsValue) value.Dispose();
    }
}

/// <summary>Reverse-mode operations for the Kumo forward pass. Parameters are owned by the
/// trainer, activations and their gradients by the episode. All matrix products use the provider.</summary>
internal sealed partial class KumoTape(LinearAlgebraProvider<float> lap, Dictionary<float[], IMatrix<float>> parameters, bool recordGradients = true) : IDisposable
{
    readonly ITransformerKernels? _native = lap is ITransformerKernels { Available: true } kernels ? kernels : null;
    internal const int MaxColumnsPerGroup = 16;
    internal bool HasGroupedKernels => _native != null;
    IMatrix<float> Like(KumoTensor x) => lap.CreateMatrix(x.Value.RowCount, x.Value.ColumnCount, false);

    readonly List<KumoTensor?> _nodes = [];
    readonly List<IDisposable> _passes = [];
    internal Dictionary<float[], KumoTensor> Leaves { get; } = [];

    KumoTensor Record(IMatrix<float> value, Action<IMatrix<float>>? back = null, bool owns = true)
    {
        var node = new KumoTensor(value, recordGradients ? back : null, owns);
        _nodes.Add(node);
        return node;
    }

    internal IMatrix<float> Matrix(int rows, int cols, float[] columnMajor)
    {
        if (columnMajor.Length != checked(rows * cols))
            throw new ArgumentException("Incorrect matrix storage size");
        var result = lap.CreateMatrix((uint)rows, (uint)cols, false);
        try {
            // on the device the copy is queued behind the work before it, so the host does not wait for the device here
            if (_native != null) _native.Upload(result, columnMajor);
            else result.Segment.CopyFrom(columnMajor);
            return result;
        }
        catch {
            result.Dispose();
            throw;
        }
    }

    internal KumoTensor Parameter(float[] storage, int rows, int cols)
    {
        if (Leaves.TryGetValue(storage, out var leaf))
            return leaf;
        if (!parameters.TryGetValue(storage, out var matrix))
            parameters.Add(storage, matrix = Matrix(rows, cols, storage));
        Leaves.Add(storage, leaf = Record(matrix, owns: false));
        leaf.RetainGradient = true;
        return leaf;
    }

    internal KumoTensor Constant(int rows, int cols, float[] values) => Record(Matrix(rows, cols, values));

    void AddGradient(KumoTensor x, float[] data)
    {
        using var matrix = Matrix(x.Rows, x.Cols, data);
        x.Accumulate(matrix);
    }

    internal KumoTensor Add(KumoTensor a, KumoTensor b)
        => Record(a.Value.Add(b.Value), dy => { a.Accumulate(dy); b.Accumulate(dy); });

    internal KumoTensor Multiply(KumoTensor a, KumoTensor b)
        => Record(a.Value.Multiply(b.Value), dy => {
            using var da = dy.TransposeAndMultiply(b.Value);
            using var db = a.Value.TransposeThisAndMultiply(dy);
            a.Accumulate(da);
            b.Accumulate(db);
        });

    internal KumoTensor Linear(KumoTensor x, KumoLinear layer)
    {
        var bias = Parameter(layer.Bias, 1, layer.Bias.Length);
        var weight = Parameter(layer.Weight, x.Cols, bias.Cols);
        var result = x.Value.Multiply(weight.Value);
        var node = Record(result, dy => {
            using var dx = dy.TransposeAndMultiply(weight.Value);
            using var dw = x.Value.TransposeThisAndMultiply(dy);
            x.Accumulate(dx);
            weight.Accumulate(dw);
            using var sums = dy.ColumnSums();
            using var sumRow = sums.Reshape(1, null);
            bias.Accumulate(sumRow);
        });
        result.AddToEachRow(bias.Value.Segment);
        return node;
    }

    internal KumoTensor Reshape(KumoTensor x, int rows, int cols)
        => Record(x.Value.Reshape((uint)rows, (uint)cols), dy => {
            using var grad = dy.Reshape((uint)x.Rows, (uint)x.Cols);
            x.Accumulate(grad);
        });

    internal KumoTensor Ones(int rows)
    {
        var data = new float[rows];
        Array.Fill(data, 1);
        return Constant(rows, 1, data);
    }

    internal KumoTensor MaskRows(KumoTensor x, float[] mask)
    {
        var weights = Constant(x.Rows, 1, mask);
        var value = x.Value.Clone();
        var node = Record(value, dy => {
            using var dx = dy.Clone();
            dx.MultiplyEachColumnWith(weights.Value.Segment);
            x.Accumulate(dx);
        });
        value.MultiplyEachColumnWith(weights.Value.Segment);
        return node;
    }

    internal KumoTensor Transpose(KumoTensor x) => Record(x.Value.Transpose(), dy => {
        using var grad = dy.Transpose();
        x.Accumulate(grad);
    });

    internal KumoTensor Borrow(IMatrix<float> matrix) => Record(matrix, owns: false);

    // Keep only boundary values on the outer tape. On backward rebuild this block on a
    // short-lived tape and merge its input and shared-parameter derivatives into the parent.
    internal KumoTensor Checkpoint(Func<KumoTape, KumoTensor[], KumoTensor> run, params KumoTensor[] inputs)
    {
        using var forward = new KumoTape(lap, parameters, false);
        var value = run(forward, Array.ConvertAll(inputs, x => forward.Borrow(x.Value))).Value;
        return Record(value.Reshape(value.RowCount, value.ColumnCount), dy => {
            using var replay = new KumoTape(lap, parameters);
            var arguments = Array.ConvertAll(inputs, x => replay.Borrow(x.Value));
            foreach (var input in arguments) input.RetainGradient = true;
            var output = run(replay, arguments);
            output.Accumulate(dy);
            replay.Propagate();
            for (int i = 0; i < inputs.Length; i++)
                if (arguments[i].Gradient is {} gradient) inputs[i].Accumulate(gradient);
            AccumulateParameters(replay);
        });
    }

    void AccumulateParameters(KumoTape replay)
    {
        foreach (var (key, leaf) in replay.Leaves)
            if (leaf.Gradient is {} grad) Parameter(key, leaf.Rows, leaf.Cols).Accumulate(grad);
    }

    internal KumoTensor RowBlocks(KumoTensor x, int start, int step, int length, int blocks)
    {
        int count = checked(length * blocks);
        if (count == x.Rows && start == 0 && (blocks == 1 || step == length)) return x;
        var matrix = lap.CreateMatrix((uint)count, (uint)x.Cols, false);
        var node = Record(matrix, dy => lap.TransferRowBlocks(dy, 0, length, x.GradientBuffer(), start, step, length, blocks, true));
        lap.TransferRowBlocks(x.Value, start, step, matrix, 0, length, length, blocks);
        return node;
    }

    internal KumoTensor Rows(KumoTensor x, int start, int count, int stride = 1) => stride == 1
        ? RowBlocks(x, start, count, count, 1) : RowBlocks(x, start, stride, 1, count);

    internal KumoTensor Columns(KumoTensor x, int start, int count)
    {
        var matrix = TransformerMath.Columns(lap, x.Value, (uint)start, (uint)count);
        return Record(matrix, dy => {
            var grad = x.GradientBuffer();
            using var part = TransformerMath.Columns(lap, grad, (uint)start, (uint)count);
            part.AddInPlace(dy);
            TransformerMath.SetColumns(grad, (uint)start, part);
        });
    }

    // Stack whole matrices or interleave one block from each matrix per group.
    internal KumoTensor Pack(int groups, params KumoTensor[] inputs)
    {
        if (inputs.Length == 1) return inputs[0];
        int rows = 0;
        foreach (var x in inputs) rows = checked(rows + x.Rows);
        int step = rows / groups;
        var matrix = lap.CreateMatrix((uint)rows, (uint)inputs[0].Cols, false);
        var node = Record(matrix, dy => {
            int start = 0;
            foreach (var x in inputs) {
                int length = x.Rows / groups;
                lap.TransferRowBlocks(dy, start, step, x.GradientBuffer(), 0, length, length, groups, true);
                start += length;
            }
        });
        int first = 0;
        foreach (var x in inputs) {
            int length = x.Rows / groups;
            lap.TransferRowBlocks(x.Value, 0, length, matrix, first, step, length, groups);
            first += length;
        }
        return node;
    }

    void GatherColumns(IMatrix<float> table, IMatrix<float> packed, int first, int count, int rows, int columns)
    {
        for (int c = 0; c < count; c++)
            lap.TransferRowBlocks(table, first + c, columns, packed, c * rows, 1, 1, rows);
    }

    void ScatterColumns(IMatrix<float> packed, IMatrix<float> table, int first, int count, int rows, int columns, bool add = false)
    {
        for (int c = 0; c < count; c++)
            lap.TransferRowBlocks(packed, c * rows, 1, table, first + c, columns, 1, rows, add);
    }

    // Keep only the two table matrices on the outer tape. During backpropagation,
    // replay one group, scatter its cell gradients and sum its shared parameter gradients.
    internal KumoTensor TrainColumnGroups(KumoTensor cells, KumoTensor points, int rows, int columns, int context,
        KumoTransformerBlock induce, KumoTransformerBlock broadcast)
    {
        // A training group includes the complete episode and its backward activations.
        int batch = Math.Clamp(16_384 / rows, 1, MaxColumnsPerGroup);
        void RunGroups(IMatrix<float> destination, bool backward)
        {
            for (int first = 0; first < columns; first += batch) {
                int count = Math.Min(batch, columns - first);
                using var packed = lap.CreateMatrix(checked((uint)(count * rows)), cells.Value.ColumnCount, false);
                GatherColumns(cells.Value, packed, first, count, rows, columns);
                using var local = new KumoTape(lap, parameters, backward);
                var input = local.Borrow(packed);
                var sharedPoints = local.Borrow(points.Value);
                input.RetainGradient = sharedPoints.RetainGradient = backward;
                var copies = new KumoTensor[count];
                Array.Fill(copies, sharedPoints);
                var summary = induce.Forward(local, local.Pack(1, copies), local.RowBlocks(input, 0, rows, context, count), count);
                var output = broadcast.Forward(local, input, summary, count);
                if (backward) {
                    GatherColumns(destination, output.GradientBuffer(), first, count, rows, columns);
                    local.Propagate();
                    ScatterColumns(input.Gradient!, cells.GradientBuffer(), first, count, rows, columns, true);
                    points.Accumulate(sharedPoints.Gradient!);
                    AccumulateParameters(local);
                }
                else
                    ScatterColumns(output.Value, destination, first, count, rows, columns);
            }
        }

        var result = Record(Like(cells), dy => RunGroups(dy, true));
        RunGroups(result.Value, false);
        return result;
    }

    // Inference only. Each group attends to its own cached keys. Restore table row
    // order before the next row-attention block and release scratch after each group.
    internal KumoTensor AttendColumnGroups(KumoTensor cells, int rows, KumoPreparedContext cache, int stage, KumoTransformerBlock block)
    {
        int columns = cache.Categories.Length;
        var output = Record(Like(cells));
        for (int first = 0; first < columns; first += cache.ColumnsPerGroup) {
            int count = Math.Min(cache.ColumnsPerGroup, columns - first);
            using var query = lap.CreateMatrix(checked((uint)(count * rows)), cells.Value.ColumnCount, false);
            GatherColumns(cells.Value, query, first, count, rows, columns);
            using var local = cache.NewTape();
            var (key, value) = cache.ColumnGroup(stage, first / cache.ColumnsPerGroup);
            var attended = block.Attend(local, local.Borrow(query), local.Borrow(key), local.Borrow(value), count);
            ScatterColumns(attended.Value, output.Value, first, count, rows, columns);
        }
        return output;
    }

    internal KumoTensor Attention(KumoTensor q, KumoTensor k, KumoTensor v, int heads, int groups = 1)
    {
        // Long context attention is exact across the full key set. Split only the query
        // axis and replay one score tile at a time when its gradient is needed.
        int maxQueries = Math.Max(1, 1_048_576 / k.Rows);
        if (groups == 1 && q.Rows > maxQueries) {
            var tiles = new KumoTensor[(q.Rows - 1) / maxQueries + 1];
            for (int first = 0; first < q.Rows; first += maxQueries)
                tiles[first / maxQueries] = Checkpoint((t, a) => t.Attention(a[0], a[1], a[2], heads),
                    Rows(q, first, Math.Min(maxQueries, q.Rows - first)), k, v);
            return Pack(1, tiles);
        }
        if (_native != null) {
            var probabilities = Record(lap.CreateMatrix((uint)(k.Rows / groups), checked((uint)(q.Rows * heads)), false));
            var output = Like(q);
            var node = Record(output, dy => {
                using var dq = Like(q);
                using var dk = Like(k);
                using var dv = Like(v);
                _native.AttentionBackward(q.Value, k.Value, v.Value, groups, heads, probabilities.Value, dy, dq, dk, dv);
                q.Accumulate(dq);
                k.Accumulate(dk);
                v.Accumulate(dv);
            });
            _native.Attention(q.Value, k.Value, v.Value, groups, heads, probabilities.Value, output);
            return node;
        }
        if (groups > 1) {
            var results = new KumoTensor[groups];
            int nq = q.Rows / groups, nk = k.Rows / groups;
            for (int g = 0; g < groups; g++)
                results[g] = Attention(Rows(q, g * nq, nq), Rows(k, g * nk, nk), Rows(v, g * nk, nk), heads);
            return Pack(1, results);
        }
        var result = lap.CreateMatrix(q.Value.RowCount, q.Value.ColumnCount, false);
        if (!recordGradients) {
            var prediction = Record(result);
            MultiHeadSelfAttention.AttendProjected(q.Value, k.Value, v.Value, result, (uint)heads);
            return prediction;
        }
        var pass = new MultiHeadSelfAttention.Pass(q.Value, result, (uint)heads);
        _passes.Add(pass);
        MultiHeadSelfAttention.AttendProjected(q.Value, k.Value, v.Value, result, (uint)heads, pass);
        return Record(result, dy => {
            using var dq = lap.CreateMatrix(q.Value.RowCount, q.Value.ColumnCount, false);
            using var dk = lap.CreateMatrix(k.Value.RowCount, k.Value.ColumnCount, false);
            using var dv = lap.CreateMatrix(v.Value.RowCount, v.Value.ColumnCount, false);
            MultiHeadSelfAttention.BackwardProjected(pass, dy, dq, dk, dv);
            q.Accumulate(dq);
            k.Accumulate(dk);
            v.Accumulate(dv);
        }, owns: false);
    }

    internal void Backward(KumoTensor output, float[] gradient)
    {
        AddGradient(output, gradient);
        Propagate();
    }

    void Propagate()
    {
        for (int i = _nodes.Count - 1; i >= 0; i--) {
            var node = _nodes[i]!;
            node.Propagate();
            if (!node.RetainGradient) {
                node.Dispose();
                _nodes[i] = null;
            }
        }
    }

    public void Dispose()
    {
        foreach (var node in _nodes) node?.Dispose();
        foreach (var pass in _passes) pass.Dispose();
    }
}
