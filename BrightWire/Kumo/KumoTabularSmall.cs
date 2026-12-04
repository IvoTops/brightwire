using System;
using System.IO;
using System.IO.Compression;
using System.Linq;
using BrightData.LinearAlgebra;

namespace BrightWire.Kumo;

/// <summary>An immutable Kumo Tabular-S model. Create a trainer to optimize a separate copy of its parameters.</summary>
public sealed partial class KumoTabularSmall
{
    const int CellWidth = 128, RowWidth = 512, Readouts = 4;
    readonly LinearAlgebraProvider<float> _lap;
    readonly float[] _numericFreq, _categoryFreq, _missing, _cellLabel, _rowLabel, _readout;
    readonly KumoLinear _numericCell, _categoryCell, _hidden, _head;
    readonly float[] _cellNorm, _rowNorm;
    readonly (float[] PointWeights, KumoTransformerBlock Induce, KumoTransformerBlock Broadcast, KumoTransformerBlock Row)[] _stages = new (float[], KumoTransformerBlock, KumoTransformerBlock, KumoTransformerBlock)[4];
    readonly float[][] _storages;
    readonly KumoTransformerBlock[] _layers = new KumoTransformerBlock[12];

    /// <summary>True for the classifier checkpoint and false for the quantile regressor.</summary>
    public bool IsClassifier { get; }

    /// <summary>Load a BrightWire Kumo checkpoint or an official NVIDIA v1.0.1 small classifier or regressor.</summary>
    public static KumoTabularSmall Load(LinearAlgebraProvider<float> provider, string checkpointPath)
    {
        ArgumentNullException.ThrowIfNull(provider);
        using var file = File.OpenRead(checkpointPath);
        if (TryLoadNative(provider, file) is {} native)
            return native;
        var classifier = KumoWeights.Identify(file);
        using var archive = new ZipArchive(file, ZipArchiveMode.Read);
        return new KumoTabularSmall(provider, new KumoWeights(archive, classifier), classifier);
    }

    internal KumoTabularSmall(LinearAlgebraProvider<float> provider, KumoWeights weights, bool classifier)
    {
        _lap = provider;
        IsClassifier = classifier;
        _numericFreq = weights.Read(3 * 32, 1.7f);
        _categoryFreq = weights.Read(3 * 32, 1.7f);
        _numericCell = weights.Linear(64, CellWidth);
        _categoryCell = weights.Linear(64, CellWidth);
        _missing = weights.Read(CellWidth * 3, 0.5f);
        _cellLabel = weights.Read(CellWidth * (classifier ? 10 : 1), 0.5f);
        _rowLabel = weights.Read(RowWidth * (classifier ? 10 : 1), 0.5f);
        _readout = weights.Read(Readouts * CellWidth, 0.035f);
        var frequency = weights.Read(16, rotary: true);
        for (int i = 0; i < _stages.Length; i++) {
            var points = weights.Read(128 * CellWidth, 0.035f);
            _stages[i] = (
                points,
                new(weights, CellWidth, 4, true),
                new(weights, CellWidth, 4, false),
                new(weights, CellWidth, 4, true, frequency)
            );
        }
        _cellNorm = weights.Read(CellWidth, ones: true);
        for (int i = 0; i < _layers.Length; i++)
            _layers[i] = new(weights, RowWidth, 8, true);
        _rowNorm = weights.Read(RowWidth, ones: true);
        _hidden = weights.Linear(RowWidth, 2 * RowWidth);
        _head = weights.Linear(2 * RowWidth, classifier ? 10 : 999);
        _storages = weights.Storages.ToArray();
    }

    /// <summary>Evaluate the checkpoint on one prepared estimator. Context labels are zero-based
    /// class indices (0..9) or standardized regression targets. Features are already scaled and
    /// ordered, categorical features contain scaled category codes, and NaN denotes missing.
    /// Returns ten raw logits or 999 raw quantile predictions per query in input order.</summary>
    public float[][] Forward(float[][] context, float[] labels, float[][] query, bool[] categorical)
    {
        ValidateEpisode(context, labels, query, categorical);
        if (query.Length == 0) return [];
        using var fit = PrepareContext(context, labels, categorical);
        return fit.Predict(query);
    }

    internal float[][] ValidateEpisode(float[][] context, float[] labels, float[][] query, bool[] categorical)
    {
        ArgumentNullException.ThrowIfNull(context);
        ArgumentNullException.ThrowIfNull(labels);
        ArgumentNullException.ThrowIfNull(query);
        ArgumentNullException.ThrowIfNull(categorical);
        if (context.Length == 0 || labels.Length != context.Length)
            throw new ArgumentException("Supply a target for every row in the nonempty context");
        foreach (var label in labels) {
            if (!float.IsFinite(label) || (IsClassifier && (label < 0 || label >= 10 || label != (int)label)))
                throw new ArgumentException("Invalid context target for this checkpoint", nameof(labels));
        }
        float[][] rows = [..context, ..query];
        foreach (var row in rows) {
            if (row == null || row.Length != categorical.Length || Array.Exists(row, float.IsInfinity))
                throw new ArgumentException("Every row must match the feature schema and contain finite values or NaN");
        }
        return rows;
    }

    internal static float[] ContextMeans(float[][] rows, int contextLength, int columns)
    {
        var means = new float[columns];
        for (int c = 0; c < means.Length; c++) {
            double sum = 0;
            int count = 0;
            for (int r = 0; r < contextLength; r++) {
                var row = rows[r];
                if (float.IsNaN(row[c]))
                    continue;
                sum += row[c];
                count++;
            }
            means[c] = count == 0 ? 0f : (float)(sum / count);
        }

        return means;
    }

}
