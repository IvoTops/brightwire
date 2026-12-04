using System;
using System.Collections.Generic;
using System.Linq;
using System.Globalization;
using System.Threading.Tasks;
using BrightData;
using BrightData.LinearAlgebra;
using BrightWire.ExecutionGraph.Node.Transformer;

namespace BrightWire.Kumo;

/// <summary>Full-parameter episodic stochastic gradient descent for Kumo Tabular-S.
/// Each step predicts labeled query rows from a separate labeled context. A trainer owns its
/// device weights. Export an immutable model for inference or saving.</summary>
public sealed class KumoTrainer : IDisposable
{
    readonly KumoTabularSmall _model;
    readonly LinearAlgebraProvider<float> _provider;
    readonly Dictionary<float[], IMatrix<float>> _parameters = [];
    readonly object _sync = new();
    bool _disposed;

    internal KumoTrainer(KumoTabularSmall model, LinearAlgebraProvider<float> provider)
        => (_model, _provider) = (model, provider);

    /// <summary>Train on a pair of labeled BrightData tables. Preprocessing, category codes
    /// and target standardization are fitted on context alone. The seed selects one feature
    /// transformation and ordering. Episodes for a classifier use up to ten context classes.</summary>
    public async Task<double> TrainStepAsync(IDataTable context, IDataTable labeledQuery, uint? targetColumn = null,
        float learningRate = 1e-3f, float maxGradientNorm = 1f, int seed = 0)
    {
        var table = await KumoTable.Read(context, labeledQuery, targetColumn, supervised: true);
        var random = new Random(seed);
        var order = Enumerable.Range(0, table.Columns.Count).ToArray();
        random.Shuffle(order);
        var (train, test, categorical) = table.Prepare(order[..Math.Min(order.Length, 500)], random.Next(4), random);
        float[] labels, targets;
        if (_model.IsClassifier) {
            var classes = table.Targets.Distinct().Order(KumoTable.CategoryOrder).ToArray();
            if (classes.Length > 10)
                throw new ArgumentException("A Kumo classifier training episode supports up to ten classes");
            random.Shuffle(classes);
            var index = classes.Select((label, i) => (label, i)).ToDictionary(x => x.label, x => x.i);
            float Encode(object value) => index.TryGetValue(value, out var i) ? i :
                throw new ArgumentException("A query class is absent from the context");
            labels = Array.ConvertAll(table.Targets, Encode);
            targets = Array.ConvertAll(table.QueryTargets!, Encode);
        }
        else {
            var target = targetColumn ?? context.GetTargetColumn()!.Value;
            if (!context.ColumnTypes[target].IsNumeric()) throw new ArgumentException("Regression targets must be numeric");
            double Number(object x) => Convert.ToDouble(x, CultureInfo.InvariantCulture);
            var y = Array.ConvertAll(table.Targets, Number);
            var (mean, std) = KumoScaling.Moments(y);
            float Standardize(double x) => (float)((x - mean) / (std == 0 ? 1 : std));
            labels = Array.ConvertAll(y, Standardize);
            targets = Array.ConvertAll(table.QueryTargets!, x => Standardize(Number(x)));
        }
        return TrainStep(train, labels, test, targets, categorical, learningRate, maxGradientNorm);
    }

    /// <summary>Take one full-model update and return the mean query loss before the update.
    /// Input features and context labels follow Forward's prepared-estimator convention.
    /// Regression query targets must use the same context-derived standardization.
    /// Classification uses cross-entropy over classes present in context. Regression uses
    /// mean pinball loss over all 999 quantiles. Set maxGradientNorm to zero to disable clipping.</summary>
    public double TrainStep(float[][] context, float[] contextLabels, float[][] query, float[] queryTargets,
        bool[] categorical, float learningRate = 1e-3f, float maxGradientNorm = 1f)
    {
        if (!float.IsFinite(learningRate) || learningRate <= 0)
            throw new ArgumentOutOfRangeException(nameof(learningRate));
        if (!float.IsFinite(maxGradientNorm) || maxGradientNorm < 0)
            throw new ArgumentOutOfRangeException(nameof(maxGradientNorm));
        var rows = _model.ValidateEpisode(context, contextLabels, query, categorical);
        ArgumentNullException.ThrowIfNull(queryTargets);
        if (query.Length == 0 || queryTargets.Length != query.Length)
            throw new ArgumentException("Supply at least one query row and a target for every query", nameof(queryTargets));
        if (queryTargets.Any(v => !float.IsFinite(v)) || (_model.IsClassifier && queryTargets.Except(contextLabels).Any()))
            throw new ArgumentException("Query targets must be finite and classification targets must be present in context", nameof(queryTargets));

        lock (_sync) {
            ObjectDisposedException.ThrowIf(_disposed, this);
            _provider.BindThread();
            using var tape = new KumoTape(_provider, _parameters);
            var output = _model.TrainingForward(tape, rows, contextLabels, categorical);
            var (loss, gradient) = Loss(output, queryTargets, contextLabels, _model.IsClassifier);
            if (!double.IsFinite(loss))
                throw new ArithmeticException("Non-finite Kumo training loss");
            tape.Backward(output, gradient);
            ApplyGradients(tape.Leaves, learningRate, maxGradientNorm);
            return loss;
        }
    }

    internal static (double Loss, float[] Gradient) Loss(KumoTensor output, float[] targets, float[] contextLabels, bool classifier)
    {
        var values = TransformerMath.Read(output.Value.Segment);
        int n = output.Rows;
        var gradient = new float[values.Length];
        double sum = 0;
        if (classifier) {
            var classes = contextLabels.Select(v => (int)v).Distinct().ToArray();
            for (int r = 0; r < n; r++) {
                float max = float.NegativeInfinity;
                foreach (int c in classes) max = Math.Max(max, values[c * n + r]);
                double denominator = 0;
                foreach (int c in classes) denominator += Math.Exp(values[c * n + r] - max);
                int target = (int)targets[r];
                sum += Math.Log(denominator) + ((double)max - values[target * n + r]);
                foreach (int c in classes) {
                    var p = Math.Exp(values[c * n + r] - max) / denominator;
                    gradient[c * n + r] = (float)((p - (c == target ? 1 : 0)) / n);
                }
            }
            return (sum / n, gradient);
        }
        for (int c = 0; c < output.Cols; c++) {
            double level = (c + 1.0) / (output.Cols + 1);
            for (int r = 0; r < n; r++) {
                int i = c * n + r;
                double residual = (double)targets[r] - values[i];
                double slope = residual > 0 ? -level : residual < 0 ? 1 - level : 0;
                sum -= residual * slope;
                gradient[i] = (float)(slope / values.Length);
            }
        }
        return (sum / values.Length, gradient);
    }

    void ApplyGradients(Dictionary<float[], KumoTensor> leaves, float learningRate, float clip)
    {
        double squaredNorm = 0;
        foreach (var leaf in leaves.Values) {
            if (leaf.Gradient is not {} grad) continue;
            double tensorNorm = grad.L2Norm();
            if (double.IsFinite(tensorNorm))
                squaredNorm += tensorNorm * tensorNorm;
            else {
                // A finite FP32 gradient can overflow an FP32 sum of squares. Recover
                // its norm in double, while still rejecting individual NaNs or infinities.
                foreach (float v in TransformerMath.Read(grad.Segment))
                    squaredNorm += (double)v * v;
            }
        }
        if (!double.IsFinite(squaredNorm))
            throw new ArithmeticException("Non-finite Kumo parameter gradient");
        double norm = Math.Sqrt(squaredNorm);
        float rate = clip > 0 && norm > clip ? (float)(learningRate * (clip / norm)) : learningRate;

        // Finish and validate every provider update before publishing any of them. A failed
        // allocation or invalid step leaves the previous snapshot available for a retry.
        var next = new Dictionary<float[], IMatrix<float>>();
        try {
            foreach (var (key, leaf) in leaves) {
                if (leaf.Gradient is not {} grad) continue;
                var updated = leaf.Value.Clone();
                next.Add(key, updated);
                updated.AddInPlace(grad, 1, -rate);
                if (!updated.IsEntirelyFinite())
                    throw new ArithmeticException("Kumo update produced non-finite weights");
            }
            // Swap first, then dispose the displaced matrices. No cleanup path can
            // dispose the new weights once they have been installed.
            foreach (var key in leaves.Keys) {
                if (!next.TryGetValue(key, out var updated)) continue;
                next[key] = _parameters[key];
                _parameters[key] = updated;
            }
        }
        finally {
            foreach (var matrix in next.Values) matrix.Dispose();
        }
    }

    /// <summary>Snapshot the current weights for prediction, checkpointing or a separate trainer.</summary>
    public KumoTabularSmall ExportModel()
    {
        lock (_sync) {
            ObjectDisposedException.ThrowIf(_disposed, this);
            _provider.BindThread();
            return _model.Snapshot(_parameters);
        }
    }

    /// <inheritdoc />
    public void Dispose()
    {
        lock (_sync) {
            if (_disposed) return;
            _provider.BindThread();
            _disposed = true;
            foreach (var matrix in _parameters.Values) matrix.Dispose();
            _parameters.Clear();
        }
    }
}
