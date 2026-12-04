using System;
using BrightWire.ExecutionGraph.Node.Transformer;

namespace BrightWire.Kumo;

internal sealed partial class KumoTape
{
    internal KumoTensor Gelu(KumoTensor x)
    {
        if (_native != null) {
            var value = Like(x);
            var node = Record(value, dy => {
                using var dx = Like(x);
                _native.Gelu(x.Value, dy, dx);
                x.Accumulate(dx);
            });
            _native.Gelu(x.Value, null, value);
            return node;
        }
        var result = x.Value.Clone();
        var resultNode = Record(result, dy => {
            var input = TransformerMath.Read(x.Value.Segment);
            var output = TransformerMath.Read(result.Segment);
            using var dx = dy.Clone();
            var grad = TransformerMath.Edit(dx.Segment, out var buffer);
            for (int i = 0; i < grad.Length; i++) {
                float v = input[i];
                float cdf = v == 0 ? 0.5f : output[i] / v;
                grad[i] *= cdf + v * 0.39894228f * MathF.Exp(-0.5f * v * v);
            }
            TransformerMath.Store(dx.Segment, buffer);
            x.Accumulate(dx);
        });
        var values = TransformerMath.Edit(result.Segment, out var copy);
        KumoTransformerBlock.Gelu(values);
        TransformerMath.Store(result.Segment, copy);
        return resultNode;
    }

    internal KumoTensor Rms(KumoTensor x, int width, float[]? gain = null)
    {
        var gamma = gain == null ? null : Parameter(gain, 1, x.Cols);
        if (_native != null) {
            var inverse = Record(lap.CreateMatrix((uint)x.Rows, (uint)(x.Cols / width), false));
            var value = Like(x);
            var node = Record(value, dy => {
                using var dx = Like(x);
                using var dg = gamma == null ? null : Like(gamma);
                _native.RmsBackward(x.Value, width, gamma?.Value, inverse.Value, dy, dx, dg);
                x.Accumulate(dx);
                if (gamma != null) gamma.Accumulate(dg!);
            });
            _native.Rms(x.Value, width, gamma?.Value, inverse.Value, value);
            return node;
        }
        var gainValues = gamma?.Value.Segment.ToNewArray();
        var source = TransformerMath.Read(x.Value.Segment);
        var inv = new float[source.Length / width];
        var result = Like(x);
        var resultNode = Record(result, dy => {
            using var dx = dy.Clone();
            var grad = TransformerMath.Edit(dx.Segment, out var buffer);
            var input = TransformerMath.Read(x.Value.Segment);
            var dg = gamma == null ? null : new float[x.Cols];
            for (int col = 0; col < x.Cols; col += width)
                for (int r = 0; r < x.Rows; r++) {
                    float dot = 0, inverse = inv[col / width * x.Rows + r];
                    for (int c = col; c < col + width; c++) {
                        int i = c * x.Rows + r;
                        float unit = input[i] * inverse;
                        if (dg != null) dg[c] += grad[i] * unit;
                        grad[i] *= gainValues?[c] ?? 1;
                        dot += grad[i] * unit;
                    }
                    for (int c = col; c < col + width; c++) {
                        int i = c * x.Rows + r;
                        grad[i] = inverse * (grad[i] - input[i] * inverse * dot / width);
                    }
                }
            TransformerMath.Store(dx.Segment, buffer);
            x.Accumulate(dx);
            if (gamma != null) AddGradient(gamma, dg!);
        });
        var output = TransformerMath.Edit(result.Segment, out var copy);
        for (int col = 0; col < x.Cols; col += width)
            for (int r = 0; r < x.Rows; r++) {
                float sum = 0;
                for (int c = col; c < col + width; c++) {
                    var v = source[c * x.Rows + r];
                    sum += v * v;
                }
                float inverse = inv[col / width * x.Rows + r] =
                    1f / MathF.Sqrt(sum / width + (gamma == null ? 1e-6f : 1.1920929e-7f));
                for (int c = col; c < col + width; c++) {
                    int i = c * x.Rows + r;
                    output[i] = source[i] * inverse * (gainValues?[c] ?? 1);
                }
            }
        TransformerMath.Store(result.Segment, copy);
        return resultNode;
    }

    internal KumoTensor Rotary(KumoTensor x, float[] frequency, int positions)
    {
        if (_native != null) {
            var freq = Parameter(frequency, 1, frequency.Length);
            var value = Like(x);
            var node = Record(value, dy => {
                using var dx = Like(x);
                _native.Rotary(dy, freq.Value, positions, -1, dx);
                x.Accumulate(dx);
            });
            _native.Rotary(x.Value, freq.Value, positions, 1, value);
            return node;
        }
        void Rotate(float[] values, int direction)
        {
            int half = frequency.Length;
            for (int c = 0; c < x.Cols; c += 2 * half)
                for (int f = 0; f < half; f++)
                    for (int r = 0; r < x.Rows; r++) {
                        var (sin, cos) = MathF.SinCos(direction * (r % positions) * frequency[f]);
                        int a = (c + f) * x.Rows + r, b = a + half * x.Rows;
                        (values[a], values[b]) = (values[a] * cos - values[b] * sin, values[a] * sin + values[b] * cos);
                    }
        }
        var data = x.Value.Segment.ToNewArray();
        Rotate(data, 1);
        return Record(Matrix(x.Rows, x.Cols, data), dy => {
            var grad = dy.Segment.ToNewArray();
            Rotate(grad, -1);
            AddGradient(x, grad);
        });
    }

    internal KumoTensor ScaleQueries(KumoTensor x, float[] coefficients, int memoryRows, KumoTensor? gate)
    {
        int heads = coefficients.Length, width = x.Cols / heads;
        var alpha = Parameter(coefficients, 1, heads);
        float length = MathF.Log(memoryRows);
        if (_native != null) {
            var value = Like(x);
            var node = Record(value, dy => {
                using var dx = Like(x);
                using var da = Like(alpha);
                using var dg = gate == null ? null : Like(gate);
                _native.ScaleQueriesBackward(x.Value, alpha.Value, gate?.Value, length, dy, dx, da, dg);
                x.Accumulate(dx);
                alpha.Accumulate(da);
                if (gate != null) gate.Accumulate(dg!);
            });
            _native.ScaleQueries(x.Value, alpha.Value, gate?.Value, length, value);
            return node;
        }
        var scales = alpha.Value.Segment.ToNewArray();
        var input = x.Value.Segment.ToNewArray();
        // Gate rows enumerate (query row, head), columns enumerate channels in the head.
        var gates = gate?.Value.Segment.ToNewArray();
        if (gates != null)
            for (int i = 0; i < gates.Length; i++) gates[i] = MathF.Tanh(gates[i]);
        var output = new float[input.Length];
        for (int c = 0; c < x.Cols; c++)
            for (int r = 0; r < x.Rows; r++) {
                int i = c * x.Rows + r, h = c / width;
                int g = (c % width * x.Rows + r) * heads + h;
                output[i] = input[i] * scales[h] * length * (1f + (gates?[g] ?? 0));
            }
        return Record(Matrix(x.Rows, x.Cols, output), dy => {
            var dx = dy.Segment.ToNewArray();
            var da = new float[heads];
            var dg = gate == null ? null : new float[input.Length];
            for (int c = 0; c < x.Cols; c++)
                for (int r = 0; r < x.Rows; r++) {
                    int i = c * x.Rows + r, h = c / width;
                    int g = (c % width * x.Rows + r) * heads + h;
                    var t = gates?[g] ?? 0;
                    var common = dx[i] * input[i] * length;
                    da[h] += common * (1 + t);
                    if (dg != null) dg[g] = common * scales[h] * (1 - t * t);
                    dx[i] *= scales[h] * length * (1 + t);
                }
            AddGradient(x, dx);
            AddGradient(alpha, da);
            if (gate != null) AddGradient(gate, dg!);
        });
    }

    // Inference only (no backward): KumoTabularSmall.QueryCellTokens' product input, cells x width
    internal KumoTensor CellInputs(KumoTensor source, float[] numericFrequencies, float[] categoryFrequencies,
        int numericBlock, int categoryBlock, int missingColumn, int width)
    {
        if (_native == null) throw new InvalidOperationException("The cell inputs need the provider's transformer kernels");
        var numeric = Parameter(numericFrequencies, 32, 3);
        var category = Parameter(categoryFrequencies, 32, 3);
        var input = Record(lap.CreateMatrix((uint)source.Rows, (uint)width, false));
        _native.KumoCellInputs(source.Value, numeric.Value, category.Value, numericBlock, categoryBlock, missingColumn, input.Value);
        return input;
    }

    internal KumoTensor Fourier(float[] values, float[] frequencies, int group)
    {
        var freq = Parameter(frequencies, 32, 3);
        if (_native != null) {
            var x = Constant(values.Length, 1, values);
            var value = lap.CreateMatrix((uint)values.Length, 64, false);
            var node = Record(value, dy => {
                using var df = lap.CreateMatrix(32, 3, true);
                _native.FourierBackward(x.Value, value, dy, group, df);
                freq.Accumulate(df);
            });
            _native.Fourier(x.Value, freq.Value, group, value);
            return node;
        }
        var weights = TransformerMath.Read(freq.Value.Segment);
        int n = values.Length;
        var output = new float[checked(n * 64)];
        for (int f = 0; f < 32; f++)
            for (int r = 0; r < n; r++)
                (output[f * n + r], output[(f + 32) * n + r]) = MathF.SinCos(values[r] * weights[group * 32 + f]);
        return Record(Matrix(n, 64, output), dy => {
            var delta = TransformerMath.Read(dy.Segment);
            var grad = new float[96];
            for (int f = 0; f < 32; f++)
                for (int r = 0; r < n; r++) {
                    int a = f * n + r, b = a + 32 * n;
                    grad[group * 32 + f] += values[r] * (delta[a] * output[b] - delta[b] * output[a]);
                }
            AddGradient(freq, grad);
        });
    }
}
