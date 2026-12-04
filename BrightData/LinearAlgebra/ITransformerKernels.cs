using System;

namespace BrightData.LinearAlgebra;

// Optional provider kernels for packed, column-major transformer tensors. All arguments have
// already been shape-checked by the caller and live on this provider. Output matrices are caller-owned.
internal interface ITransformerKernels
{
    bool Available { get; }
    void Gelu(IMatrix<float> x, IMatrix<float>? error, IMatrix<float> result);
    void Rotary(IMatrix<float> x, IMatrix<float> frequency, int positions, int direction, IMatrix<float> result);
    void Rms(IMatrix<float> x, int width, IMatrix<float>? gain, IMatrix<float> inverse, IMatrix<float> result);
    void RmsBackward(IMatrix<float> x, int width, IMatrix<float>? gain, IMatrix<float> inverse,
        IMatrix<float> dy, IMatrix<float> dx, IMatrix<float>? dg);
    void ScaleQueries(IMatrix<float> x, IMatrix<float> scale, IMatrix<float>? gate, float length, IMatrix<float> result);
    void ScaleQueriesBackward(IMatrix<float> x, IMatrix<float> scale, IMatrix<float>? gate, float length,
        IMatrix<float> dy, IMatrix<float> dx, IMatrix<float> da, IMatrix<float>? dg);
    void Fourier(IMatrix<float> x, IMatrix<float> frequency, int group, IMatrix<float> result);
    void FourierBackward(IMatrix<float> x, IMatrix<float> output, IMatrix<float> error, int group, IMatrix<float> df);
    void Attention(IMatrix<float> q, IMatrix<float> k, IMatrix<float> v, int groups, int heads,
        IMatrix<float> probabilities, IMatrix<float> result);
    void AttentionBackward(IMatrix<float> q, IMatrix<float> k, IMatrix<float> v, int groups, int heads,
        IMatrix<float> probabilities, IMatrix<float> dy, IMatrix<float> dq, IMatrix<float> dk, IMatrix<float> dv);

    /// <summary>Copies <paramref name="values"/> into <paramref name="target"/> from its start, after the work already queued and without waiting for it</summary>
    void Upload(IMatrix<float> target, ReadOnlySpan<float> values);

    /// <summary>KumoTabularSmall's query cell tokens as one product's input (cells x width): per cell its groups' Fourier features in the
    /// block of their type, the missing flags and the bias counts. <paramref name="source"/> is cells x 6: the groups' values, then their flags.</summary>
    void KumoCellInputs(IMatrix<float> source, IMatrix<float> numericFrequency, IMatrix<float> categoryFrequency,
        int numericBlock, int categoryBlock, int missingColumn, IMatrix<float> input);

    // KumoTablePredictor's host work on the device. Buffers are opaque provider blocks the caller disposes.
    /// <summary>A device copy of doubles</summary>
    IDisposable KumoUpload(ReadOnlySpan<double> values);
    /// <summary>A device block of floats</summary>
    IDisposable KumoAllocate(long floats);
    /// <summary>The query cells (column-major doubles of <paramref name="rows"/> a column) through each feature's packed map: rows x features floats, row-major</summary>
    float[] KumoMap(IDisposable columns, int rows, IDisposable parameters, int features);
    /// <summary>Each row of a column-major head output negated if asked, sorted (Array.Sort's order) and written row-major into <paramref name="dest"/> from <paramref name="offset"/> floats on</summary>
    void KumoSortRows(IMatrix<float> output, int rows, int quantiles, bool negate, IDisposable dest, long offset);
    /// <summary>Per (row, quantile) the trimmed mean over <paramref name="members"/> blocks of sorted rows, scaled to mean + std * value: rows x quantiles doubles, row-major</summary>
    double[] KumoTrimmedMean(IDisposable sorted, int rows, int quantiles, int members, int trim, double mean, double std);
}
