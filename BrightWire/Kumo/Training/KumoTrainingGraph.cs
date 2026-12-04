using System;

namespace BrightWire.Kumo;

internal sealed partial class KumoTransformerBlock
{
    internal (KumoTensor Key, KumoTensor Value) ProjectMemory(KumoTape tape, KumoTensor memory, int groups = 1)
    {
        var kv = tape.Linear(tape.Rms(memory, _width, _memoryNorm), _qkv);
        var key = tape.Columns(kv, _width, _width);
        if (_rotaryFrequency != null)
            key = tape.Rotary(key, _rotaryFrequency, memory.Rows / groups);
        return (tape.Rms(key, _width / _heads), tape.Columns(kv, 2 * _width, _width));
    }

    internal KumoTensor Forward(KumoTape tape, KumoTensor query, KumoTensor memory, int groups = 1)
    {
        var (key, value) = ProjectMemory(tape, memory, groups);
        return Attend(tape, query, key, value, groups);
    }

    internal KumoTensor Attend(KumoTape tape, KumoTensor query, KumoTensor k, KumoTensor v, int groups = 1)
    {
        int dim = _width / _heads;
        var q = tape.Columns(tape.Linear(tape.Rms(query, _width, _queryNorm), _qkv), 0, _width);
        if (_rotaryFrequency != null)
            q = tape.Rotary(q, _rotaryFrequency, query.Rows / groups);
        q = tape.Rms(q, dim);
        if (_headScale != null) {
            KumoTensor? gate = null;
            if (_gateHidden != null) {
                int rows = q.Rows;
                var folded = tape.Reshape(tape.Transpose(tape.Reshape(q, rows * dim, _heads)), rows * _heads, dim);
                gate = tape.Linear(tape.Gelu(tape.Linear(folded, _gateHidden)), _gateOutput!);
            }
            q = tape.ScaleQueries(q, _headScale, k.Rows / groups, gate);
        }
        var attended = tape.Attention(q, k, v, _heads, groups);
        var residual = tape.Add(query, tape.Linear(attended, _output));
        var hidden = tape.Gelu(tape.Linear(tape.Rms(residual, _width, _mlpNorm), _hidden));
        return tape.Add(residual, tape.Linear(hidden, _down));
    }
}

public sealed partial class KumoTabularSmall
{
    KumoTensor ContextLabels(KumoTape tape, float[] labels, int rows, float[] weights, int width)
    {
        int classes = IsClassifier ? 10 : 1;
        var encoding = new float[rows * classes];
        for (int r = 0; r < labels.Length; r++) {
            if (IsClassifier) encoding[(int)labels[r] * rows + r] = 1;
            else encoding[r] = labels[r];
        }
        return tape.Multiply(tape.Constant(rows, classes, encoding), tape.Parameter(weights, classes, width));
    }

    KumoTensor CellTokens(KumoTape tape, float[][] rows, float[] labels, bool[] categorical, float[] means)
    {
        int cols = categorical.Length, cells = checked(cols * rows.Length);
        var missing = new float[3 * cells];
        KumoTensor? tokens = null;
        for (int group = 0; group < 3; group++) {
            var values = new float[cells];
            var category = new bool[cells];
            for (int i = 0; i < cells; i++) {
                int col = (i % cols + (1 << group) - 1) % cols;
                category[i] = categorical[col];
                float value = rows[i / cols][col];
                if (float.IsNaN(value)) {
                    missing[group * cells + i] = 1;
                    value = means[col];
                }
                values[i] = value;
            }
            foreach (bool type in new[] { false, true }) {
                if (Array.IndexOf(category, type) < 0) continue;
                var fourier = tape.Fourier(values, type ? _categoryFreq : _numericFreq, group);
                var projected = tape.Linear(fourier, type ? _categoryCell : _numericCell);
                var selected = Array.IndexOf(category, !type) < 0 ? projected
                    : tape.MaskRows(projected, Array.ConvertAll(category, c => c == type ? 1f : 0f));
                tokens = tokens == null ? selected : tape.Add(tokens, selected);
            }
        }
        var flags = tape.Multiply(tape.Constant(cells, 3, missing), tape.Parameter(_missing, 3, CellWidth));
        var embedded = tape.Add(tokens!, flags);
        if (labels.Length == 0) return embedded;
        var y = ContextLabels(tape, labels, rows.Length, _cellLabel, CellWidth);
        var repeated = tape.Multiply(tape.Ones(cols), tape.Reshape(y, 1, rows.Length * CellWidth));
        return tape.Add(embedded, tape.Reshape(repeated, cells, CellWidth));
    }

    // CellTokens for query rows (no labels) on a provider with the transformer kernels, as ONE product: KumoCellInputs lays out
    // per cell its three groups' Fourier features in the block of their type, the missing flags and the bias counts, and the
    // stacked weights below sum the groups' projections, biases and missing embeddings in the product. The same terms as
    // CellTokens, summed in the product's order instead of one group at a time, so the last bits can differ.
    KumoTensor QueryCellTokens(KumoTape tape, float[][] rows, bool[] categorical, float[] means)
    {
        int cols = categorical.Length, cells = checked(cols * rows.Length);
        var source = new float[6 * cells];
        for (int group = 0; group < 3; group++)
            for (int i = 0; i < cells; i++) {
                int col = (i % cols + (1 << group) - 1) % cols;
                float value = rows[i / cols][col], flags = categorical[col] ? 2 : 0;
                if (float.IsNaN(value)) {
                    flags += 1;
                    value = means[col];
                }
                source[group * cells + i] = value;
                source[(3 + group) * cells + i] = flags;
            }
        bool numeric = Array.IndexOf(categorical, false) >= 0, category = Array.IndexOf(categorical, true) >= 0;
        var (stack, width, numericBlock, categoryBlock, missingColumn) = CellStack(numeric, category);
        var input = tape.CellInputs(tape.Constant(cells, 6, source), _numericFreq, _categoryFreq, numericBlock, categoryBlock, missingColumn, width);
        return tape.Multiply(input, tape.Parameter(stack, width, CellWidth));
    }

    // The weights of QueryCellTokens' product per types present (1 numeric, 2 categorical, 3 both), width x CellWidth column-major:
    // per type its cell projection three times (one per group), the missing embeddings, then per type its bias
    readonly (float[] Stack, int Width, int NumericBlock, int CategoryBlock, int MissingColumn)?[] _cellStacks = new (float[], int, int, int, int)?[4];
    (float[] Stack, int Width, int NumericBlock, int CategoryBlock, int MissingColumn) CellStack(bool numeric, bool category)
    {
        int key = (numeric ? 1 : 0) | (category ? 2 : 0);
        lock (_cellStacks) {
            if (_cellStacks[key] is {} ready) return ready;
            int types = key == 3 ? 2 : 1, missingColumn = 192 * types, width = missingColumn + 3 + types;
            var stack = new float[width * CellWidth];
            int row = 0;
            void Projection(KumoLinear layer)
            {
                for (int group = 0; group < 3; group++, row += 64)
                    for (int j = 0; j < CellWidth; j++)
                        for (int i = 0; i < 64; i++)
                            stack[j * width + row + i] = layer.Weight[j * 64 + i];
            }
            void Bias(KumoLinear layer)
            {
                for (int j = 0; j < CellWidth; j++) stack[j * width + row] = layer.Bias[j];
                row++;
            }
            if (numeric) Projection(_numericCell);
            if (category) Projection(_categoryCell);
            for (int g = 0; g < 3; g++, row++)
                for (int j = 0; j < CellWidth; j++)
                    stack[j * width + row] = _missing[j * 3 + g];
            if (numeric) Bias(_numericCell);
            if (category) Bias(_categoryCell);
            var ret = (stack, width, numeric ? 0 : -1, category ? (numeric ? 192 : 0) : -1, missingColumn);
            _cellStacks[key] = ret;
            return ret;
        }
    }

    // Pack independent table rows for the dense products, retaining their individual
    // attention boundaries and rotary positions. Bound the scratch space of each replay.
    const int TokensPerBatch = 2048;

    KumoTensor Encode(KumoTape tape, float[][] rows, float[] labels, bool[] categorical,
        float[] means, KumoPreparedContext? cache = null, bool fitting = false)
    {
        int n = rows.Length, cols = categorical.Length, context = labels.Length;
        int batch = Math.Max(1, TokensPerBatch / (cols + Readouts));
        if (!fitting && cache is { ColumnsPerGroup: > 1 }) {
            // Row attention uses four FP32 score matrices per independent table row. Bound both the linear activations and the
            // quadratic score scratch (256 MiB): prediction records no gradients and frees each part's scratch, and small parts
            // left the device idle between their many short kernels. Equal parts (1,024 rows at 100 columns: 2 of 512).
            long tokens = cols + Readouts;
            int most = (int)Math.Max(1, Math.Min(65_536 / tokens, 16_777_216 / tokens / tokens));
            batch = Math.Max(1, (n + (n - 1) / most) / ((n - 1) / most + 1));
        }
        var learned = tape.Parameter(_readout, CellWidth, Readouts);
        var flatReadouts = tape.Multiply(tape.Ones(n), tape.Reshape(learned, 1, RowWidth));
        var readouts = tape.Reshape(tape.Transpose(tape.Reshape(flatReadouts, n * CellWidth, Readouts)), n * Readouts, CellWidth);
        KumoTensor? cells = null;
        if (cols > 0) {
            var parts = new KumoTensor[(n - 1) / batch + 1];
            bool fused = !fitting && cache is { ColumnsPerGroup: > 1 } && context == 0 && tape.HasGroupedKernels;
            for (int start = 0; start < n; start += batch) {
                int end = Math.Min(start + batch, n);
                var part = rows[start..end];
                var targets = labels[Math.Min(start, context)..Math.Min(end, context)];
                parts[start / batch] = fused ? tape.Checkpoint((t, _) => QueryCellTokens(t, part, categorical, means))
                    : tape.Checkpoint((t, _) => CellTokens(t, part, targets, categorical, means));
            }
            cells = tape.Pack(1, parts);
        }

        for (int s = 0; s < _stages.Length; s++) {
            var stage = _stages[s];
            if (cells != null && !fitting && cache is { ColumnsPerGroup: > 1 })
                cells = tape.AttendColumnGroups(cells, n, cache, s, stage.Broadcast);
            else if (cells != null && cache == null && tape.HasGroupedKernels) {
                var points = tape.Transpose(tape.Parameter(stage.PointWeights, CellWidth, 128));
                cells = tape.TrainColumnGroups(cells, points, n, cols, context, stage.Induce, stage.Broadcast);
            }
            else if (cells != null) {
                var pointStorage = tape.Parameter(stage.PointWeights, CellWidth, 128);
                var points = tape.Transpose(pointStorage);
                var columns = new KumoTensor[cols];
                for (int c = 0; c < cols; c++) {
                    var column = tape.Rows(cells, c, n, cols);
                    if (cache == null) {
                        columns[c] = tape.Checkpoint((t, a) => {
                            var summary = stage.Induce.Forward(t, a[1], t.Rows(a[0], 0, context));
                            return stage.Broadcast.Forward(t, a[0], summary);
                        }, column, points);
                    }
                    else if (fitting) {
                        columns[c] = tape.Checkpoint((t, a) => {
                            var summary = stage.Induce.Forward(t, a[1], a[0]);
                            var memory = stage.Broadcast.ProjectMemory(t, summary);
                            cache.SaveColumn(s, c, memory);
                            return stage.Broadcast.Attend(t, a[0], memory.Key, memory.Value);
                        }, column, points);
                    }
                    else {
                        var (k, v) = cache.ColumnGroup(s, c);
                        columns[c] = tape.Checkpoint((t, a) => stage.Broadcast.Attend(t, a[0], t.Borrow(k), t.Borrow(v)), column);
                    }
                }
                cells = tape.Pack(n, columns);
            }

            var tokens = cells == null ? readouts : tape.Pack(n, readouts, cells);
            bool last = s == _stages.Length - 1;
            var encoded = new KumoTensor[(n - 1) / batch + 1];
            int stride = Readouts + cols;
            for (int r = 0; r < n; r += batch) {
                int groups = Math.Min(n - r, batch);
                var part = tape.Rows(tokens, r * stride, groups * stride);
                encoded[r / batch] = tape.Checkpoint((t, a) => stage.Row.Forward(t,
                    last ? t.RowBlocks(a[0], 0, stride, Readouts, groups) : a[0], a[0], groups), part);
            }
            var packed = tape.Pack(1, encoded);
            readouts = last ? packed : tape.RowBlocks(packed, 0, stride, Readouts, n);
            cells = !last && cols > 0 ? tape.RowBlocks(packed, Readouts, stride, cols, n) : null;
        }
        var normalised = tape.Rms(readouts, CellWidth, _cellNorm);
        var flat = tape.Reshape(tape.Transpose(tape.Reshape(normalised, Readouts, n * CellWidth)), n, RowWidth);
        return labels.Length == 0 ? flat : tape.Add(flat, ContextLabels(tape, labels, n, _rowLabel, RowWidth));
    }

    internal KumoTensor TrainingForward(KumoTape tape, float[][] rows, float[] labels, bool[] categorical)
    {
        int context = labels.Length, n = rows.Length;
        var x = Encode(tape, rows, labels, categorical, ContextMeans(rows, context, categorical.Length));
        for (int i = 0; i < _layers.Length; i++) {
            var layer = _layers[i];
            bool last = i == _layers.Length - 1;
            x = tape.Checkpoint((t, a) => layer.Forward(t, last ? t.Rows(a[0], context, n - context) : a[0],
                t.Rows(a[0], 0, context)), x);
        }
        return Head(tape, x);
    }

    KumoTensor Head(KumoTape tape, KumoTensor x)
        => tape.Linear(tape.Gelu(tape.Linear(tape.Rms(x, RowWidth, _rowNorm), _hidden)), _head);
}
