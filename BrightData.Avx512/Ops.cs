using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace BrightData.Avx512
{
    // The operations the loops in Kernels are compiled for. Each is a small struct; constants are broadcast once, in the constructor.

    internal readonly struct AddOp : IBinaryOp
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector512<float> Invoke(Vector512<float> x, Vector512<float> y) => x + y;
    }

    internal readonly struct SubtractOp : IBinaryOp
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector512<float> Invoke(Vector512<float> x, Vector512<float> y) => x - y;
    }

    internal readonly struct MultiplyOp : IBinaryOp
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector512<float> Invoke(Vector512<float> x, Vector512<float> y) => x * y;
    }

    internal readonly struct DivideOp : IBinaryOp
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector512<float> Invoke(Vector512<float> x, Vector512<float> y) => x / y;
    }

    /// <summary>x * c1 + y * c2 (the second product fused into the sum)</summary>
    internal readonly struct AddScaledOp(float c1, float c2) : IBinaryOp
    {
        readonly Vector512<float> _c1 = Vector512.Create(c1), _c2 = Vector512.Create(c2);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector512<float> Invoke(Vector512<float> x, Vector512<float> y) => Avx512F.FusedMultiplyAdd(x, _c1, y * _c2);
    }

    /// <summary>x * c1 - y * c2</summary>
    internal readonly struct SubtractScaledOp(float c1, float c2) : IBinaryOp
    {
        readonly Vector512<float> _c1 = Vector512.Create(c1), _c2 = Vector512.Create(c2);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector512<float> Invoke(Vector512<float> x, Vector512<float> y) => Avx512F.FusedMultiplySubtract(x, _c1, y * _c2);
    }

    /// <summary>x + y * scalar</summary>
    internal readonly struct AddMultipleOp(float scalar) : IBinaryOp
    {
        readonly Vector512<float> _scalar = Vector512.Create(scalar);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector512<float> Invoke(Vector512<float> x, Vector512<float> y) => Avx512F.FusedMultiplyAdd(y, _scalar, x);
    }

    internal readonly struct AddScalarOp(float scalar) : IUnaryOp
    {
        readonly Vector512<float> _scalar = Vector512.Create(scalar);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector512<float> Invoke(Vector512<float> x) => x + _scalar;
    }

    internal readonly struct MultiplyScalarOp(float scalar) : IUnaryOp
    {
        readonly Vector512<float> _scalar = Vector512.Create(scalar);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector512<float> Invoke(Vector512<float> x) => x * _scalar;
    }

    internal readonly struct CopyOp : IUnaryOp
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector512<float> Invoke(Vector512<float> x) => x;
    }

    internal readonly struct AbsOp : IUnaryOp
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector512<float> Invoke(Vector512<float> x) => Vector512.Abs(x);
    }

    internal readonly struct SquaredOp : IUnaryOp
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector512<float> Invoke(Vector512<float> x) => x * x;
    }

    /// <summary>sqrt(x + adjustment)</summary>
    internal readonly struct SqrtOp(float adjustment) : IUnaryOp
    {
        readonly Vector512<float> _adjustment = Vector512.Create(adjustment);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector512<float> Invoke(Vector512<float> x) => Vector512.Sqrt(x + _adjustment);
    }

    internal readonly struct ExpOp : IUnaryOp
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector512<float> Invoke(Vector512<float> x) => Vector512.Exp(x);
    }

    /// <summary>exp(x - offset): a softmax's numerators, offset the segment's maximum</summary>
    internal readonly struct ExpMinusOp(float offset) : IUnaryOp
    {
        readonly Vector512<float> _offset = Vector512.Create(offset);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector512<float> Invoke(Vector512<float> x) => Vector512.Exp(x - _offset);
    }

    internal readonly struct LogOp : IUnaryOp
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector512<float> Invoke(Vector512<float> x) => Vector512.Log(x);
    }

    /// <summary>1 / (1 + exp(-x))</summary>
    internal readonly struct SigmoidOp : IUnaryOp
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector512<float> Invoke(Vector512<float> x) => Vector512<float>.One / (Vector512<float>.One + Vector512.Exp(-x));
    }

    /// <summary>s * (1 - s), s the sigmoid of x</summary>
    internal readonly struct SigmoidDerivativeOp : IUnaryOp
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector512<float> Invoke(Vector512<float> x)
        {
            var sigmoid = Vector512<float>.One / (Vector512<float>.One + Vector512.Exp(-x));
            return Avx512F.FusedMultiplyAddNegated(sigmoid, sigmoid, sigmoid);
        }
    }

    /// <summary>
    /// tanh(x). From |x| = 1/8 up: (1 - e) / (1 + e), e = exp(-2|x|), which cannot overflow and is 1 for a large |x|. Below 1/8 the
    /// subtraction would cancel, so there the odd power series up to x^9 (the next term is under 1e-11 of the result).
    /// A few units in the last place at worst, just above 1/8.
    /// </summary>
    internal readonly struct TanhOp : IUnaryOp
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector512<float> Invoke(Vector512<float> x) => Tanh(x);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector512<float> Tanh(Vector512<float> x)
        {
            var one = Vector512<float>.One;
            var abs = Vector512.Abs(x);
            var e = Vector512.Exp(abs * Vector512.Create(-2f));
            var large = Vector512.CopySign((one - e) / (one + e), x);

            // x * (1 - x^2/3 + 2x^4/15 - 17x^6/315 + 62x^8/2835)
            var x2 = x * x;
            var series = Vector512.Create(62f / 2835f);
            series = Avx512F.FusedMultiplyAdd(series, x2, Vector512.Create(-17f / 315f));
            series = Avx512F.FusedMultiplyAdd(series, x2, Vector512.Create(2f / 15f));
            series = Avx512F.FusedMultiplyAdd(series, x2, Vector512.Create(-1f / 3f));
            series = Avx512F.FusedMultiplyAdd(series, x2, one);
            var small = x * series;

            // a NaN fails the comparison and takes the large branch, which keeps it a NaN
            return Vector512.ConditionalSelect(Vector512.LessThan(abs, Vector512.Create(0.125f)), small, large);
        }
    }

    /// <summary>1 - tanh(x)^2</summary>
    internal readonly struct TanhDerivativeOp : IUnaryOp
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector512<float> Invoke(Vector512<float> x)
        {
            var tanh = TanhOp.Tanh(x);
            return Avx512F.FusedMultiplyAddNegated(tanh, tanh, Vector512<float>.One);
        }
    }

    /// <summary>x &lt;= 0 ? 0 : x</summary>
    internal readonly struct ReluOp : IUnaryOp
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector512<float> Invoke(Vector512<float> x) => Vector512.ConditionalSelect(Vector512.LessThanOrEqual(x, Vector512<float>.Zero), Vector512<float>.Zero, x);
    }

    /// <summary>x &lt;= 0 ? 0 : 1</summary>
    internal readonly struct ReluDerivativeOp : IUnaryOp
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector512<float> Invoke(Vector512<float> x) => Vector512.ConditionalSelect(Vector512.LessThanOrEqual(x, Vector512<float>.Zero), Vector512<float>.Zero, Vector512<float>.One);
    }

    /// <summary>x &lt;= 0 ? 0.01 * x : x</summary>
    internal readonly struct LeakyReluOp : IUnaryOp
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector512<float> Invoke(Vector512<float> x) => Vector512.ConditionalSelect(Vector512.LessThanOrEqual(x, Vector512<float>.Zero), x * Vector512.Create(0.01f), x);
    }

    /// <summary>x &lt;= 0 ? 0.01 : 1</summary>
    internal readonly struct LeakyReluDerivativeOp : IUnaryOp
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector512<float> Invoke(Vector512<float> x) => Vector512.ConditionalSelect(Vector512.LessThanOrEqual(x, Vector512<float>.Zero), Vector512.Create(0.01f), Vector512<float>.One);
    }

    /// <summary>
    /// NaN becomes 0; below the minimum the minimum; above the maximum the maximum. The minimum wins when both apply, as in the
    /// default provider
    /// </summary>
    internal readonly struct ConstrainOp(float min, float max) : IUnaryOp
    {
        readonly Vector512<float> _min = Vector512.Create(min), _max = Vector512.Create(max);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector512<float> Invoke(Vector512<float> x)
        {
            var ret = Vector512.ConditionalSelect(Vector512.GreaterThan(x, _max), _max, x);
            ret = Vector512.ConditionalSelect(Vector512.LessThan(x, _min), _min, ret);
            return Vector512.ConditionalSelect(Vector512.IsNaN(x), Vector512<float>.Zero, ret);
        }
    }

    /// <summary>x &gt;= middle ? upper : lower</summary>
    internal readonly struct RoundOp(float lower, float upper) : IUnaryOp
    {
        readonly Vector512<float> _lower = Vector512.Create(lower), _upper = Vector512.Create(upper), _middle = Vector512.Create(lower + (upper - lower) / 2f);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector512<float> Invoke(Vector512<float> x) => Vector512.ConditionalSelect(Vector512.GreaterThanOrEqual(x, _middle), _upper, _lower);
    }

    /// <summary>Moves x towards zero by the coefficient (positive), stopping at zero</summary>
    internal readonly struct L1RegularisationOp(float coefficient) : IUnaryOp
    {
        readonly Vector512<float> _coefficient = Vector512.Create(coefficient);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector512<float> Invoke(Vector512<float> x)
        {
            var abs = Vector512.Abs(x);
            var reduced = Vector512.CopySign(abs - _coefficient, x);
            return Vector512.ConditionalSelect(Vector512.LessThanOrEqual(abs, _coefficient), Vector512<float>.Zero, reduced);
        }
    }

    internal readonly struct SumOp : IReduceOp
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector512<float> Invoke(Vector512<float> total, Vector512<float> x) => total + x;
    }

    internal readonly struct SumAbsOp : IReduceOp
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector512<float> Invoke(Vector512<float> total, Vector512<float> x) => total + Vector512.Abs(x);
    }

    internal readonly struct SumSquaresOp : IReduceOp
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector512<float> Invoke(Vector512<float> total, Vector512<float> x) => Avx512F.FusedMultiplyAdd(x, x, total);
    }

    /// <summary>The sum of (x - mean)^2</summary>
    internal readonly struct SumSquaredDeviationOp(float mean) : IReduceOp
    {
        readonly Vector512<float> _mean = Vector512.Create(mean);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector512<float> Invoke(Vector512<float> total, Vector512<float> x)
        {
            var d = x - _mean;
            return Avx512F.FusedMultiplyAdd(d, d, total);
        }
    }

    internal readonly struct DotOp : IReduce2Op
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector512<float> Invoke(Vector512<float> total, Vector512<float> x, Vector512<float> y) => Avx512F.FusedMultiplyAdd(x, y, total);
    }

    /// <summary>The sum of (x - y)^2</summary>
    internal readonly struct SumSquaredDifferenceOp : IReduce2Op
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector512<float> Invoke(Vector512<float> total, Vector512<float> x, Vector512<float> y)
        {
            var d = x - y;
            return Avx512F.FusedMultiplyAdd(d, d, total);
        }
    }

    /// <summary>The sum of |x - y|</summary>
    internal readonly struct SumAbsDifferenceOp : IReduce2Op
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector512<float> Invoke(Vector512<float> total, Vector512<float> x, Vector512<float> y) => total + Vector512.Abs(x - y);
    }
}
