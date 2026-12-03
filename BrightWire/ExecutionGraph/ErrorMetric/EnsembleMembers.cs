using System;
using BrightData;
using BrightWire.ExecutionGraph.Node.Ensemble;
using BrightWire.ExecutionGraph.Node.Transformer;

namespace BrightWire.ExecutionGraph.ErrorMetric
{
    /// <summary>
    /// An error metric for an ensemble whose members are trained each on its own loss (TabM, https://arxiv.org/abs/2410.24210):
    /// while training the graph's output holds the members' rows one member after the other (members x n rows) and the batch has
    /// n targets, so the gradient is the inner metric's of each member's rows against the same targets. An output of n rows (the
    /// members' mean, as the graph makes it outside training) goes to the inner metric as it is.
    /// The metrics of this library all give target - output: for those the members' gradient is one pass of subtractions. Any
    /// other metric is asked a member at a time.
    /// </summary>
    internal class EnsembleMembers(IErrorMetric metric, uint members) : IErrorMetric
    {
        // the built-in metrics, whose gradient is target - output value by value
        readonly bool _isDifference = metric is Quadratic or CrossEntropy or BinaryClassification or OneHotEncoding;

        public IMatrix<float> CalculateGradient(IMatrix<float> output, IMatrix<float> targetOutput)
        {
            if (output.RowCount == targetOutput.RowCount)
                return metric.CalculateGradient(output, targetOutput);
            if (members == 0 || output.RowCount != targetOutput.RowCount * members)
                throw new ArgumentException($"{output.RowCount} rows of output for {targetOutput.RowCount} targets and {members} members");

            var n = (int)targetOutput.RowCount;
            var rows = (int)output.RowCount;
            var columns = (int)output.ColumnCount;
            var lap = output.LinearAlgebraProvider;
            var ret = lap.CreateMatrix(output.RowCount, output.ColumnCount, false);
            var all = TransformerMath.Read(output.Segment);
            var into = EnsembleMath.Fresh(ret.Segment, out var copy);
            if (_isDifference) {
                if (targetOutput.ColumnCount != output.ColumnCount)
                    throw new ArgumentException($"Targets of {targetOutput.ColumnCount} columns for an output of {output.ColumnCount}");
                var target = TransformerMath.Read(targetOutput.Segment);
                for (var c = 0; c < columns; c++) {
                    for (var m = 0; m < members; m++)
                        EnsembleMath.Subtract(target.Slice(c * n, n), all.Slice(c * rows + m * n, n), into.Slice(c * rows + m * n, n));
                }
            }
            else {
                using var member = lap.CreateMatrix(targetOutput.RowCount, output.ColumnCount, false);
                for (var m = 0; m < members; m++) {
                    var values = EnsembleMath.Fresh(member.Segment, out var memberCopy);
                    for (var c = 0; c < columns; c++)
                        all.Slice(c * rows + m * n, n).CopyTo(values.Slice(c * n, n));
                    TransformerMath.Store(member.Segment, memberCopy);

                    using var gradient = metric.CalculateGradient(member, targetOutput);
                    var g = TransformerMath.Read(gradient.Segment);
                    for (var c = 0; c < columns; c++)
                        g.Slice(c * n, n).CopyTo(into.Slice(c * rows + m * n, n));
                }
            }
            TransformerMath.Store(ret.Segment, copy);
            return ret;
        }

        public float Compute(IReadOnlyVector<float> output, IReadOnlyVector<float> targetOutput) => metric.Compute(output, targetOutput);

        public float Compute(float[] output, float[] targetOutput) => metric.Compute(output, targetOutput);

        public bool DisplayAsPercentage => metric.DisplayAsPercentage;
    }
}
