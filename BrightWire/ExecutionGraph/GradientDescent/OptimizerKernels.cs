using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace BrightWire.ExecutionGraph.GradientDescent
{
    /// <summary>
    /// One AdamW step's numbers, the same for every value of a parameter
    /// </summary>
    /// <param name="Beta1">First moment decay</param>
    /// <param name="Beta2">Second moment decay</param>
    /// <param name="Correction1">1 - beta1 ^ step</param>
    /// <param name="Correction2">1 - beta2 ^ step</param>
    /// <param name="Epsilon">Added to the root of the corrected second moment</param>
    /// <param name="Keep">1 - learning rate x weight decay: what is left of a value before its update is added</param>
    /// <param name="Rate">The learning rate</param>
    internal readonly record struct AdamWStep(float Beta1, float Beta2, float Correction1, float Correction2, float Epsilon, float Keep, float Rate);

    /// <summary>
    /// The optimisers' passes over a parameter's values (TabMOptimizer, NativeMuon): 16 floats a step on AVX-512, then 8 a step on
    /// AVX2 for what is left, then one at a time. The value by value passes do the same IEEE operations in the same order on every
    /// path (no fused multiply-add), so a value comes out the same wherever it lies and on any machine; the sums (ColumnSums,
    /// MuonMomentum's squares) add in another order on each path. A value counts as finite when value x 0 is 0 (an infinity or NaN
    /// gives NaN), summed over the pass and compared once at its end.
    /// </summary>
    internal static class OptimizerKernels
    {
        /// <summary>True when every value is finite</summary>
        public static bool AllFinite(ReadOnlySpan<float> values)
        {
            var i = 0;
            var n = values.Length;
            ref var v = ref MemoryMarshal.GetReference(values);
            var finite = true;
            if (Vector512.IsHardwareAccelerated) {
                var check = Vector512<float>.Zero;
                for (; i <= n - Vector512<float>.Count; i += Vector512<float>.Count)
                    check += Vector512.LoadUnsafe(ref v, (nuint)i) * Vector512<float>.Zero;
                finite = check == Vector512<float>.Zero;
            }
            if (Vector256.IsHardwareAccelerated) {
                var check = Vector256<float>.Zero;
                for (; i <= n - Vector256<float>.Count; i += Vector256<float>.Count)
                    check += Vector256.LoadUnsafe(ref v, (nuint)i) * Vector256<float>.Zero;
                finite &= check == Vector256<float>.Zero;
            }
            var tail = 0f;
            for (; i < n; i++)
                tail += values[i] * 0f;
            return finite && tail == 0f;
        }

        /// <summary>
        /// The sum of each column of a matrix stored column by column (a column's rows are one run): a feed forward layer's bias
        /// gradient from the rows' error signal
        /// </summary>
        public static void ColumnSums(ReadOnlySpan<float> matrix, int rows, Span<float> into)
        {
            if ((long)rows * into.Length != matrix.Length)
                throw new ArgumentException("a sum for each column of the matrix");
            for (var c = 0; c < into.Length; c++)
                into[c] = Sum(matrix.Slice(c * rows, rows));
        }

        static float Sum(ReadOnlySpan<float> values)
        {
            var i = 0;
            var n = values.Length;
            ref var v = ref MemoryMarshal.GetReference(values);
            var ret = 0f;
            if (Vector512.IsHardwareAccelerated && n >= Vector512<float>.Count) {
                var sum = Vector512<float>.Zero;
                for (; i <= n - Vector512<float>.Count; i += Vector512<float>.Count)
                    sum += Vector512.LoadUnsafe(ref v, (nuint)i);
                ret += Vector512.Sum(sum);
            }
            if (Vector256.IsHardwareAccelerated && n - i >= Vector256<float>.Count) {
                var sum = Vector256<float>.Zero;
                for (; i <= n - Vector256<float>.Count; i += Vector256<float>.Count)
                    sum += Vector256.LoadUnsafe(ref v, (nuint)i);
                ret += Vector256.Sum(sum);
            }
            for (; i < n; i++)
                ret += values[i];
            return ret;
        }

        // AdamW's value: value x keep + rate x (m / c1) / (sqrt(s / c2) + eps), upstream's adam_update in one place for every path
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static float AdamWValue(float value, float m, float s, in AdamWStep step) => value * step.Keep + step.Rate * (m / step.Correction1 / (MathF.Sqrt(s / step.Correction2) + step.Epsilon));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static Vector512<float> AdamWValue(Vector512<float> value, Vector512<float> m, Vector512<float> s, in AdamWStep step)
            => value * step.Keep + step.Rate * (m / step.Correction1 / (Vector512.Sqrt(s / step.Correction2) + Vector512.Create(step.Epsilon)));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static Vector256<float> AdamWValue(Vector256<float> value, Vector256<float> m, Vector256<float> s, in AdamWStep step)
            => value * step.Keep + step.Rate * (m / step.Correction1 / (Vector256.Sqrt(s / step.Correction2) + Vector256.Create(step.Epsilon)));

        /// <summary>
        /// AdamW's moments after this step (nextFirst = beta1 x first + (1 - beta1) x gradient, nextSecond = beta2 x second +
        /// (1 - beta2) x gradient²), the current ones left as they are; true when they and the values the step makes
        /// (<see cref="AdamWCommit"/>) are all finite. Nothing of the parameter is changed
        /// </summary>
        public static bool AdamWPrepare(ReadOnlySpan<float> gradient, ReadOnlySpan<float> first, ReadOnlySpan<float> second, ReadOnlySpan<float> values,
            Span<float> nextFirst, Span<float> nextSecond, in AdamWStep step)
        {
            var n = values.Length;
            if (gradient.Length != n || first.Length != n || second.Length != n || nextFirst.Length != n || nextSecond.Length != n)
                throw new ArgumentException("AdamW: a gradient and moments for each value");
            var i = 0;
            ref var g = ref MemoryMarshal.GetReference(gradient);
            ref var m = ref MemoryMarshal.GetReference(first);
            ref var s = ref MemoryMarshal.GetReference(second);
            ref var p = ref MemoryMarshal.GetReference(values);
            ref var nm = ref MemoryMarshal.GetReference(nextFirst);
            ref var ns = ref MemoryMarshal.GetReference(nextSecond);
            float b1 = step.Beta1, b2 = step.Beta2, a1 = 1f - step.Beta1, a2 = 1f - step.Beta2;
            var finite = true;
            if (Vector512.IsHardwareAccelerated) {
                var check = Vector512<float>.Zero;
                for (; i <= n - Vector512<float>.Count; i += Vector512<float>.Count) {
                    var gi = Vector512.LoadUnsafe(ref g, (nuint)i);
                    var mi = b1 * Vector512.LoadUnsafe(ref m, (nuint)i) + a1 * gi;
                    var si = b2 * Vector512.LoadUnsafe(ref s, (nuint)i) + a2 * (gi * gi);
                    mi.StoreUnsafe(ref nm, (nuint)i);
                    si.StoreUnsafe(ref ns, (nuint)i);
                    check += mi * Vector512<float>.Zero + si * Vector512<float>.Zero + AdamWValue(Vector512.LoadUnsafe(ref p, (nuint)i), mi, si, step) * Vector512<float>.Zero;
                }
                finite = check == Vector512<float>.Zero;
            }
            if (Vector256.IsHardwareAccelerated) {
                var check = Vector256<float>.Zero;
                for (; i <= n - Vector256<float>.Count; i += Vector256<float>.Count) {
                    var gi = Vector256.LoadUnsafe(ref g, (nuint)i);
                    var mi = b1 * Vector256.LoadUnsafe(ref m, (nuint)i) + a1 * gi;
                    var si = b2 * Vector256.LoadUnsafe(ref s, (nuint)i) + a2 * (gi * gi);
                    mi.StoreUnsafe(ref nm, (nuint)i);
                    si.StoreUnsafe(ref ns, (nuint)i);
                    check += mi * Vector256<float>.Zero + si * Vector256<float>.Zero + AdamWValue(Vector256.LoadUnsafe(ref p, (nuint)i), mi, si, step) * Vector256<float>.Zero;
                }
                finite &= check == Vector256<float>.Zero;
            }
            var tail = 0f;
            for (; i < n; i++) {
                var gi = gradient[i];
                var mi = b1 * first[i] + a1 * gi;
                var si = b2 * second[i] + a2 * (gi * gi);
                nextFirst[i] = mi;
                nextSecond[i] = si;
                tail += mi * 0f + si * 0f + AdamWValue(values[i], mi, si, step) * 0f;
            }
            return finite && tail == 0f;
        }

        /// <summary>
        /// The parameter's values after an AdamW step, in place, from the moments <see cref="AdamWPrepare"/> made: the values it checked
        /// </summary>
        public static void AdamWCommit(Span<float> values, ReadOnlySpan<float> nextFirst, ReadOnlySpan<float> nextSecond, in AdamWStep step)
        {
            var n = values.Length;
            if (nextFirst.Length != n || nextSecond.Length != n)
                throw new ArgumentException("AdamW: moments for each value");
            var i = 0;
            ref var p = ref MemoryMarshal.GetReference(values);
            ref var m = ref MemoryMarshal.GetReference(nextFirst);
            ref var s = ref MemoryMarshal.GetReference(nextSecond);
            if (Vector512.IsHardwareAccelerated) {
                for (; i <= n - Vector512<float>.Count; i += Vector512<float>.Count)
                    AdamWValue(Vector512.LoadUnsafe(ref p, (nuint)i), Vector512.LoadUnsafe(ref m, (nuint)i), Vector512.LoadUnsafe(ref s, (nuint)i), step).StoreUnsafe(ref p, (nuint)i);
            }
            if (Vector256.IsHardwareAccelerated) {
                for (; i <= n - Vector256<float>.Count; i += Vector256<float>.Count)
                    AdamWValue(Vector256.LoadUnsafe(ref p, (nuint)i), Vector256.LoadUnsafe(ref m, (nuint)i), Vector256.LoadUnsafe(ref s, (nuint)i), step).StoreUnsafe(ref p, (nuint)i);
            }
            for (; i < n; i++)
                values[i] = AdamWValue(values[i], nextFirst[i], nextSecond[i], step);
        }

        /// <summary>
        /// Muon's momentum after this step (nextMomentum = beta x momentum + (1 - beta) x gradient, the current one left as it is) and
        /// the Nesterov blend that is orthogonalised (blend = (1 - beta) x gradient + beta x nextMomentum); returns the blend's sum of
        /// squares (in doubles), which is not finite when a value is not
        /// </summary>
        public static double MuonMomentum(ReadOnlySpan<float> gradient, ReadOnlySpan<float> momentum, Span<float> nextMomentum, Span<float> blend, float beta)
        {
            var n = gradient.Length;
            if (momentum.Length != n || nextMomentum.Length != n || blend.Length != n)
                throw new ArgumentException("Muon: a momentum for each value");
            var i = 0;
            ref var g = ref MemoryMarshal.GetReference(gradient);
            ref var m = ref MemoryMarshal.GetReference(momentum);
            ref var nm = ref MemoryMarshal.GetReference(nextMomentum);
            ref var u = ref MemoryMarshal.GetReference(blend);
            var a = 1f - beta;
            var ret = 0.0;
            if (Vector512.IsHardwareAccelerated) {
                var squares = Vector512<double>.Zero;
                for (; i <= n - Vector512<float>.Count; i += Vector512<float>.Count) {
                    var gi = Vector512.LoadUnsafe(ref g, (nuint)i);
                    var mi = beta * Vector512.LoadUnsafe(ref m, (nuint)i) + a * gi;
                    var ui = a * gi + beta * mi;
                    mi.StoreUnsafe(ref nm, (nuint)i);
                    ui.StoreUnsafe(ref u, (nuint)i);
                    var (lower, upper) = Vector512.Widen(ui);
                    squares += lower * lower + upper * upper;
                }
                ret += Vector512.Sum(squares);
            }
            if (Vector256.IsHardwareAccelerated) {
                var squares = Vector256<double>.Zero;
                for (; i <= n - Vector256<float>.Count; i += Vector256<float>.Count) {
                    var gi = Vector256.LoadUnsafe(ref g, (nuint)i);
                    var mi = beta * Vector256.LoadUnsafe(ref m, (nuint)i) + a * gi;
                    var ui = a * gi + beta * mi;
                    mi.StoreUnsafe(ref nm, (nuint)i);
                    ui.StoreUnsafe(ref u, (nuint)i);
                    var (lower, upper) = Vector256.Widen(ui);
                    squares += lower * lower + upper * upper;
                }
                ret += Vector256.Sum(squares);
            }
            for (; i < n; i++) {
                var gi = gradient[i];
                var mi = beta * momentum[i] + a * gi;
                var ui = a * gi + beta * mi;
                nextMomentum[i] = mi;
                blend[i] = ui;
                ret += (double)ui * ui;
            }
            return ret;
        }

        /// <summary>True when every value x keep + rate x update (<see cref="Step"/>) is finite; nothing is changed</summary>
        public static bool StepIsFinite(ReadOnlySpan<float> values, ReadOnlySpan<float> update, float keep, float rate)
        {
            var n = values.Length;
            if (update.Length != n)
                throw new ArgumentException("an update for each value");
            var i = 0;
            ref var p = ref MemoryMarshal.GetReference(values);
            ref var u = ref MemoryMarshal.GetReference(update);
            var finite = true;
            if (Vector512.IsHardwareAccelerated) {
                var check = Vector512<float>.Zero;
                for (; i <= n - Vector512<float>.Count; i += Vector512<float>.Count)
                    check += (Vector512.LoadUnsafe(ref p, (nuint)i) * keep + rate * Vector512.LoadUnsafe(ref u, (nuint)i)) * Vector512<float>.Zero;
                finite = check == Vector512<float>.Zero;
            }
            if (Vector256.IsHardwareAccelerated) {
                var check = Vector256<float>.Zero;
                for (; i <= n - Vector256<float>.Count; i += Vector256<float>.Count)
                    check += (Vector256.LoadUnsafe(ref p, (nuint)i) * keep + rate * Vector256.LoadUnsafe(ref u, (nuint)i)) * Vector256<float>.Zero;
                finite &= check == Vector256<float>.Zero;
            }
            var tail = 0f;
            for (; i < n; i++)
                tail += (values[i] * keep + rate * update[i]) * 0f;
            return finite && tail == 0f;
        }

        /// <summary>values = values x keep + rate x update, in place (Muon's step: decoupled decay, then the orthogonalised update)</summary>
        public static void Step(Span<float> values, ReadOnlySpan<float> update, float keep, float rate)
        {
            var n = values.Length;
            if (update.Length != n)
                throw new ArgumentException("an update for each value");
            var i = 0;
            ref var p = ref MemoryMarshal.GetReference(values);
            ref var u = ref MemoryMarshal.GetReference(update);
            if (Vector512.IsHardwareAccelerated) {
                for (; i <= n - Vector512<float>.Count; i += Vector512<float>.Count)
                    (Vector512.LoadUnsafe(ref p, (nuint)i) * keep + rate * Vector512.LoadUnsafe(ref u, (nuint)i)).StoreUnsafe(ref p, (nuint)i);
            }
            if (Vector256.IsHardwareAccelerated) {
                for (; i <= n - Vector256<float>.Count; i += Vector256<float>.Count)
                    (Vector256.LoadUnsafe(ref p, (nuint)i) * keep + rate * Vector256.LoadUnsafe(ref u, (nuint)i)).StoreUnsafe(ref p, (nuint)i);
            }
            for (; i < n; i++)
                values[i] = values[i] * keep + rate * update[i];
        }
    }
}
