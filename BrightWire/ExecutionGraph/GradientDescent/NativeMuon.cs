// Adapted from KellerJordan/Muon, f98f1cacc0263b04290753e32be8d498c1efc806.
// Copyright (c) 2024 Keller Jordan. MIT; see ThirdParty/Muon/LICENSE.txt.
using System;
using BrightData;
using BrightWire.ExecutionGraph.Node.Ensemble;
using BrightWire.ExecutionGraph.Node.Transformer;

namespace BrightWire.ExecutionGraph.GradientDescent
{
    /// <summary>
    /// Single-device Muon update, using the existing FP32 provider instead of upstream's BF16 arithmetic.
    /// BrightWire weights are input x output, the transpose of PyTorch Linear weights. The aspect-ratio
    /// adjustment must therefore use columns / rows. BrightWire errors are descent directions, so callers ADD the update.
    /// </summary>
    internal static class NativeMuon
    {
        /// <summary>The upstream revision the equations were taken from</summary>
        public const string UpstreamRevision = "f98f1cacc0263b04290753e32be8d498c1efc806";

        // upstream's quintic Newton-Schulz coefficients and step count
        const float A = 3.4445f, B = -4.7750f, C = 2.0315f;
        const int Steps = 5;

        /// <summary>
        /// Muon's momentum step and the orthogonalised update of a parameter: <paramref name="nextMomentum"/> gets the momentum after
        /// this step (<paramref name="momentum"/> is left as it is), and the returned matrix (the parameter's shape, the caller's to
        /// dispose) is the Newton-Schulz orthogonalisation of the Nesterov blend - to be added times the learning rate x
        /// <paramref name="scale"/> (upstream's sqrt(max(1, outputs / inputs))).
        /// The blend is made straight into the matrix's memory, and a tall matrix (more inputs than outputs) is iterated on its
        /// own side, X + X (b XᵀX + c (XᵀX)²) - the transpose of upstream's iteration on Xᵀ, with no transposes made
        /// </summary>
        internal static IMatrix<float> Orthogonalise(IMatrix<float> parameter, ReadOnlySpan<float> gradient, ReadOnlySpan<float> momentum, Span<float> nextMomentum, float beta, out float scale)
        {
            var lap = parameter.LinearAlgebraProvider;
            var rows = parameter.RowCount;
            var columns = parameter.ColumnCount;
            IMatrix<float>? x = lap.CreateMatrix(rows, columns, false);
            try {
                var blend = EnsembleMath.Fresh(x.Segment, out var copy);
                var squares = OptimizerKernels.MuonMomentum(gradient, momentum, nextMomentum, blend, beta);
                TransformerMath.Store(x.Segment, copy);
                if (!double.IsFinite(squares))
                    throw new ArithmeticException("Non-finite Muon momentum; no optimiser step was applied");

                // spectral norm at most 1: divided by the Frobenius norm (the same on both sides of a transpose)
                x.MultiplyInPlace((float)(1.0 / (Math.Sqrt(squares) + 1e-7)));
                // the iteration works with the smaller Gram matrix: X Xᵀ for a wide matrix (upstream's own case), Xᵀ X for a tall one
                var tall = rows > columns;
                for (var step = 0; step < Steps; step++) {
                    using var gram = tall ? x.TransposeThisAndMultiply(x) : x.TransposeAndMultiply(x);
                    using var polynomial = gram.Multiply(gram);
                    polynomial.MultiplyInPlace(C);
                    polynomial.AddInPlace(gram, 1f, B);
                    var next = tall ? x.Multiply(polynomial) : polynomial.Multiply(x);
                    next.AddInPlace(x, 1f, A);
                    x.Dispose();
                    x = next;
                }
                scale = MathF.Sqrt(Math.Max(1f, (float)columns / rows));
                var ret = x;
                x = null;
                return ret;
            }
            finally {
                x?.Dispose();
            }
        }
    }
}
