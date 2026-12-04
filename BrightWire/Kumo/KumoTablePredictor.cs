using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Threading.Tasks;
using BrightData;
using BrightData.LinearAlgebra;
using BrightWire.ExecutionGraph.Node.Transformer;

namespace BrightWire.Kumo;

/// <summary>A fitted Kumo table ensemble. Query tables use the original feature schema and may omit the target.</summary>
public sealed class KumoTablePredictor : IDisposable
{
    sealed record Feature(int Column, KumoScaling.FittedMap Fitted, int Sign)
    {
        internal Func<double, double> Map => Fitted.Map;
    }
    sealed record TaskModel(float[] Labels, int[]? Codes)
    {
        internal KumoPreparedContext? Fit;
    }
    sealed record Member(Feature[] Features, bool[] Categories, int Shift, TaskModel[] Tasks)
    {
        internal float[][]? Context;
        // the features' packed maps on a CUDA provider (PackMaps), uploaded at the first device prediction
        internal IDisposable? DeviceMaps;
    }

    // a regressor's quantiles a row (the head's outputs)
    const int Quantiles = 999;

    readonly KumoTabularSmall _model;
    readonly LinearAlgebraProvider<float> _provider;
    readonly KumoTableSchema _schema;
    readonly object _sync = new();
    readonly Dictionary<float[], IMatrix<float>> _parameters = [];
    readonly List<Member> _members = [];
    object[] _classes = [];
    double _mean, _std;
    bool _disposed;

    internal KumoTablePredictor(KumoTabularSmall model, LinearAlgebraProvider<float> provider, KumoTableSchema schema)
        => (_model, _provider, _schema) = (model, provider, schema);

    internal void Initialize(int estimators, int seed, bool retain)
    {
        float[] labels;
        if (_model.IsClassifier) {
            _classes = _schema.Targets.Distinct().Order(KumoTable.CategoryOrder).ToArray();
            if (_classes.Length == 1) return;
            var index = _classes.Select((label, i) => (label, i)).ToDictionary(x => x.label, x => x.i);
            labels = Array.ConvertAll(_schema.Targets, value => (float)index[value]);
        }
        else {
            if (!_schema.NumericTarget) throw new ArgumentException("Regression targets must be numeric");
            var y = Array.ConvertAll(_schema.Targets, x => Convert.ToDouble(x, CultureInfo.InvariantCulture));
            if (Array.Exists(y, v => !double.IsFinite(v))) throw new ArgumentException("Regression targets must be finite");
            (_mean, _std) = KumoScaling.Moments(y);
            if (_std == 0) return;
            labels = Array.ConvertAll(y, x => (float)((x - _mean) / _std));
        }

        var random = new Random(seed);
        var orders = KumoTabularSmall.ColumnOrders(_schema.Columns.Count, estimators, random);
        var offsets = Enumerable.Range(0, _classes.Length).ToArray();
        var values = _schema.Columns.Select(c => c.Values).ToArray();
        for (int e = 0; e < estimators; e++) {
            int shift = 0;
            if (_model.IsClassifier) {
                if (e % offsets.Length == 0) random.Shuffle(offsets);
                shift = offsets[e % offsets.Length];
            }
            var features = Array.ConvertAll(orders[e], c => {
                var col = _schema.Columns[c];
                int sign = !col.Categorical && random.Next(2) == 1 ? -1 : 1;
                return new Feature(c, KumoScaling.FitMap(col.Values, e % 4), sign);
            });
            if (!_model.IsClassifier) shift = random.Next(2) == 1 ? -1 : 1;
            var targets = _model.IsClassifier ? Array.ConvertAll(labels, v => (float)(((int)v + shift) % offsets.Length))
                : Array.ConvertAll(labels, v => v * shift);
            TaskModel[] tasks = _classes.Length <= 10 ? [new(targets, null)]
                : Array.ConvertAll(KumoTabularSmall.DrawCodebook(_classes.Length, random),
                    codes => new TaskModel(Array.ConvertAll(targets, x => (float)codes[(int)x]), codes));
            var member = new Member(features, Array.ConvertAll(orders[e], c => _schema.Columns[c].Categorical), shift, tasks);
            _members.Add(member);
            var context = Transform(member, values, labels.Length);
            if (retain) {
                foreach (var task in tasks) task.Fit = _model.PrepareContext(context, task.Labels, member.Categories, _parameters);
            }
            else member.Context = context;
        }
    }

    static float[][] Transform(Member member, double[][] columns, int n)
    {
        var rows = new float[n][];
        for (int r = 0; r < n; r++) rows[r] = new float[member.Features.Length];
        for (int c = 0; c < member.Features.Length; c++) {
            var feature = member.Features[c];
            var source = columns[feature.Column];
            for (int r = 0; r < n; r++) rows[r][c] = (float)(feature.Sign * feature.Map(source[r]));
        }
        return rows;
    }

    float[][] Predict(Member member, TaskModel task, float[][] query)
    {
        if (task.Fit != null) return task.Fit.Predict(query);
        using var fit = _model.PrepareContext(member.Context!, task.Labels, member.Categories, _parameters);
        return fit.Predict(query);
    }

    /// <summary>Predict probabilities in the accompanying class order for a new query table.</summary>
    public async Task<(object[] Classes, float[][] Probabilities)> PredictClassesAsync(IDataTable query)
    {
        if (!_model.IsClassifier) throw new InvalidOperationException("Classification requires a classifier");
        var (columns, _) = await _schema.ReadQuery(query);
        int n = (int)query.RowCount;
        lock (_sync) {
            ObjectDisposedException.ThrowIf(_disposed, this);
            var result = Enumerable.Range(0, n).Select(_ => new float[_classes.Length]).ToArray();
            if (_classes.Length == 1) foreach (var row in result) row[0] = 1;
            else if (n > 0) {
                foreach (var member in _members) {
                    var test = Transform(member, columns, n);
                    var counts = new int[_classes.Length];
                    foreach (var task in member.Tasks)
                        for (int c = 0; c < counts.Length; c++)
                            if (task.Codes == null || task.Codes[c] != 9) counts[c]++;
                    foreach (var task in member.Tasks) {
                        var scores = Predict(member, task, test);
                        for (int r = 0; r < n; r++) {
                            var row = scores[r];
                            double normalizer = 0;
                            if (task.Codes != null) {
                                float max = row.Max();
                                normalizer = max + Math.Log(row.Sum(x => Math.Exp(x - max)));
                            }
                            for (int c = 0; c < _classes.Length; c++) {
                                int shifted = (c + member.Shift) % _classes.Length;
                                int code = task.Codes?[shifted] ?? shifted;
                                if (task.Codes == null || code != 9)
                                    result[r][c] += (float)((row[code] - normalizer) / counts[shifted]);
                            }
                        }
                    }
                }
                foreach (var row in result) TransformerKernels.Softmax(row, 1f / _members.Count);
            }
            return ((object[])_classes.Clone(), result);
        }
    }

    /// <summary>Predict 999 ordered regression quantiles in the original target units.</summary>
    public async Task<double[][]> PredictQuantilesAsync(IDataTable query)
    {
        if (_model.IsClassifier) throw new InvalidOperationException("Regression requires a regressor");
        var (columns, _) = await _schema.ReadQuery(query);
        int n = (int)query.RowCount;
        lock (_sync) {
            ObjectDisposedException.ThrowIf(_disposed, this);
            var result = Enumerable.Range(0, n).Select(_ => new double[Quantiles]).ToArray();
            if (_std == 0 || n == 0) {
                foreach (var row in result) Array.Fill(row, _mean);
                return result;
            }
            if (LastQuantilesOnDevice = DeviceQuantiles(columns, n, result))
                return result;
            var scores = new List<float[][]>(_members.Count);
            foreach (var member in _members) {
                var predictions = Predict(member, member.Tasks[0], Transform(member, columns, n));
                foreach (var row in predictions) {
                    if (member.Shift < 0) for (int q = 0; q < row.Length; q++) row[q] = -row[q];
                    Array.Sort(row);
                }
                scores.Add(predictions);
            }
            int trim = scores.Count / 5;
            var samples = new float[scores.Count];
            for (int r = 0; r < n; r++)
                for (int q = 0; q < Quantiles; q++) {
                    for (int e = 0; e < scores.Count; e++) samples[e] = scores[e][r][q];
                    Array.Sort(samples);
                    double sum = 0;
                    for (int e = trim; e < samples.Length - trim; e++) sum += samples[e];
                    result[r][q] = _mean + _std * (sum / (samples.Length - 2 * trim));
                }
            return result;
        }
    }

    /// <summary>Whether a provider with the Kumo kernels (CUDA) maps, sorts and averages the quantiles on the device; false runs
    /// the host code there too (to compare the two)</summary>
    internal bool DeviceQuantilesEnabled { get; set; } = true;

    /// <summary>Whether the last <see cref="PredictQuantilesAsync"/> ran on the device</summary>
    internal bool LastQuantilesOnDevice { get; private set; }

    // The host work of PredictQuantilesAsync on the device: per chunk of rows the query's columns uploaded once, each estimator's
    // feature maps (KumoMap), its predictions sorted row by row where the head left them (KumoSortRows) and the trimmed mean over the
    // estimators (KumoTrimmedMean), which alone comes back. The same numbers as the host code: the sorts and sums to the bit, the
    // maps wherever the device's exp, log1p, expm1 and hypot round as .NET's do.
    bool DeviceQuantiles(double[][] columns, int n, double[][] result)
    {
        if (!DeviceQuantilesEnabled || _provider is not ITransformerKernels { Available: true } kernels || _members.Count > 64)
            return false;
        _provider.BindThread();
        int members = _members.Count, trim = members / 5;
        // the estimators' sorted rows of a chunk on the device: about 64 MB of floats
        int chunk = Math.Min(n, Math.Max(1024, 16_777_216 / (members * Quantiles)));
        foreach (var member in _members) member.DeviceMaps ??= kernels.KumoUpload(PackMaps(member));
        var packed = new double[columns.Length * chunk];
        for (int first = 0; first < n; first += chunk) {
            int rows = Math.Min(chunk, n - first);
            for (int c = 0; c < columns.Length; c++) Array.Copy(columns[c], first, packed, c * rows, rows);
            using var device = kernels.KumoUpload(packed.AsSpan(0, columns.Length * rows));
            using var sorted = kernels.KumoAllocate((long)members * rows * Quantiles);
            for (int e = 0; e < members; e++) {
                var member = _members[e];
                int features = member.Features.Length;
                var cells = kernels.KumoMap(device, rows, member.DeviceMaps!, features);
                var query = new float[rows][];
                for (int r = 0; r < rows; r++) query[r] = cells.AsSpan(r * features, features).ToArray();
                var task = member.Tasks[0];
                long offset = (long)e * rows * Quantiles;
                if (task.Fit != null) task.Fit.PredictSorted(query, kernels, sorted, offset, Quantiles, member.Shift < 0);
                else {
                    using var fit = _model.PrepareContext(member.Context!, task.Labels, member.Categories, _parameters);
                    fit.PredictSorted(query, kernels, sorted, offset, Quantiles, member.Shift < 0);
                }
            }
            var means = kernels.KumoTrimmedMean(sorted, rows, Quantiles, members, trim, _mean, _std);
            for (int r = 0; r < rows; r++) Array.Copy(means, r * Quantiles, result[first + r], 0, Quantiles);
        }
        return true;
    }

    // A member's features for KumoMap: 16 doubles a feature [column, kind, mean, std, low, high, sign, a, b, c, knot offset,
    // knot count], the rank maps' knots and probabilities after them
    static double[] PackMaps(Member member)
    {
        var features = member.Features;
        int next = 16 * features.Length;
        var ret = new double[next + features.Sum(f => 2 * (f.Fitted.Knots?.Length ?? 0))];
        for (int j = 0; j < features.Length; j++) {
            var (feature, map) = (features[j], features[j].Fitted);
            var header = ret.AsSpan(16 * j, 16);
            header[0] = feature.Column;
            header[1] = map.Kind;
            header[2] = map.Mean;
            header[3] = map.Std;
            header[4] = map.Low;
            header[5] = map.High;
            header[6] = feature.Sign;
            header[7] = map.A;
            header[8] = map.B;
            header[9] = map.C;
            if (map.Knots != null) {
                header[10] = next;
                header[11] = map.Knots.Length;
                map.Knots.CopyTo(ret, next);
                map.P!.CopyTo(ret, next + map.Knots.Length);
                next += 2 * map.Knots.Length;
            }
        }
        return ret;
    }

    /// <inheritdoc />
    public void Dispose()
    {
        lock (_sync) {
            if (_disposed) return;
            _provider.BindThread();
            _disposed = true;
            foreach (var member in _members) {
                member.DeviceMaps?.Dispose();
                member.DeviceMaps = null;
            }
            foreach (var member in _members)
                foreach (var task in member.Tasks) task.Fit?.Dispose();
            _members.Clear();
            foreach (var matrix in _parameters.Values) matrix.Dispose();
            _parameters.Clear();
        }
    }
}
