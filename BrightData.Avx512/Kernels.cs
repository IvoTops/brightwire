using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace BrightData.Avx512
{
    /// <summary>One vector in, one vector out</summary>
    internal interface IUnaryOp
    {
        Vector512<float> Invoke(Vector512<float> x);
    }

    /// <summary>Two vectors in, one vector out</summary>
    internal interface IBinaryOp
    {
        Vector512<float> Invoke(Vector512<float> x, Vector512<float> y);
    }

    /// <summary>Folds a vector into a running total</summary>
    internal interface IReduceOp
    {
        Vector512<float> Invoke(Vector512<float> total, Vector512<float> x);
    }

    /// <summary>Folds a pair of vectors into a running total</summary>
    internal interface IReduce2Op
    {
        Vector512<float> Invoke(Vector512<float> total, Vector512<float> x, Vector512<float> y);
    }

    /// <summary>
    /// The loops every element wise operation and reduction runs on: sixteen floats a step, the last (partial) step through an AVX-512
    /// mask instead of a scalar loop. The operation is a struct type parameter, so each loop is compiled once per operation with the
    /// operation inlined - no delegate call per vector.
    /// </summary>
    internal static unsafe class Kernels
    {
        public const int Width = 16;

        // Handing work to other threads costs some tens of microseconds, in which one thread adds about a million floats or takes the
        // exponential of about 150,000 (measured on a Ryzen 9 9950X3D): below that a second thread only slows things down.

        /// <summary>Elements each thread should at least get in an operation that only moves memory (add, multiply, relu...)</summary>
        public const int CheapGrain = 1 << 19;

        /// <summary>Elements each thread should at least get in an operation that computes (exp, log, tanh, sigmoid...)</summary>
        public const int CostlyGrain = 1 << 17;

        /// <summary>A mask with the first <paramref name="count"/> (1..15) elements set</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector512<float> TailMask(nint count) => Vector512.LessThan(Vector512<int>.Indices, Vector512.Create((int)count)).AsSingle();

        // The loops are compiled fully optimised from their first call (AggressiveOptimization): the runtime's quick first version of a
        // method does not turn vector operations into instructions, and was ten times slower until it was replaced.

        /// <summary>r = op(x); r may be x</summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public static void Unary<TOp>(float* x, float* r, nint n, TOp op) where TOp : struct, IUnaryOp
        {
            nint i = 0;
            for (; i <= n - Width; i += Width)
                op.Invoke(Vector512.Load(x + i)).Store(r + i);
            if (i < n) {
                var mask = TailMask(n - i);
                Avx512F.MaskStore(r + i, mask, op.Invoke(Avx512F.MaskLoad(x + i, mask, Vector512<float>.Zero)));
            }
        }

        /// <summary>r = op(x, y); r may be x or y</summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public static void Binary<TOp>(float* x, float* y, float* r, nint n, TOp op) where TOp : struct, IBinaryOp
        {
            nint i = 0;
            for (; i <= n - Width; i += Width)
                op.Invoke(Vector512.Load(x + i), Vector512.Load(y + i)).Store(r + i);
            if (i < n) {
                var mask = TailMask(n - i);
                var zero = Vector512<float>.Zero;
                Avx512F.MaskStore(r + i, mask, op.Invoke(Avx512F.MaskLoad(x + i, mask, zero), Avx512F.MaskLoad(y + i, mask, zero)));
            }
        }

        /// <summary>The sum over all elements of what op folds in. Four running totals, so the additions do not wait on each other</summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public static float Reduce<TOp>(float* x, nint n, TOp op) where TOp : struct, IReduceOp
        {
            Vector512<float> t0 = Vector512<float>.Zero, t1 = t0, t2 = t0, t3 = t0;
            nint i = 0;
            for (; i <= n - 4 * Width; i += 4 * Width) {
                t0 = op.Invoke(t0, Vector512.Load(x + i));
                t1 = op.Invoke(t1, Vector512.Load(x + i + Width));
                t2 = op.Invoke(t2, Vector512.Load(x + i + 2 * Width));
                t3 = op.Invoke(t3, Vector512.Load(x + i + 3 * Width));
            }
            for (; i <= n - Width; i += Width)
                t0 = op.Invoke(t0, Vector512.Load(x + i));
            if (i < n) {
                // only the elements inside the mask take the update
                var mask = TailMask(n - i);
                t1 = Vector512.ConditionalSelect(mask, op.Invoke(t1, Avx512F.MaskLoad(x + i, mask, Vector512<float>.Zero)), t1);
            }
            return Vector512.Sum((t0 + t1) + (t2 + t3));
        }

        /// <summary>The sum over all element pairs of what op folds in</summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public static float Reduce<TOp>(float* x, float* y, nint n, TOp op) where TOp : struct, IReduce2Op
        {
            Vector512<float> t0 = Vector512<float>.Zero, t1 = t0, t2 = t0, t3 = t0;
            nint i = 0;
            for (; i <= n - 4 * Width; i += 4 * Width) {
                t0 = op.Invoke(t0, Vector512.Load(x + i), Vector512.Load(y + i));
                t1 = op.Invoke(t1, Vector512.Load(x + i + Width), Vector512.Load(y + i + Width));
                t2 = op.Invoke(t2, Vector512.Load(x + i + 2 * Width), Vector512.Load(y + i + 2 * Width));
                t3 = op.Invoke(t3, Vector512.Load(x + i + 3 * Width), Vector512.Load(y + i + 3 * Width));
            }
            for (; i <= n - Width; i += Width)
                t0 = op.Invoke(t0, Vector512.Load(x + i), Vector512.Load(y + i));
            if (i < n) {
                var mask = TailMask(n - i);
                var zero = Vector512<float>.Zero;
                t1 = Vector512.ConditionalSelect(mask, op.Invoke(t1, Avx512F.MaskLoad(x + i, mask, zero), Avx512F.MaskLoad(y + i, mask, zero)), t1);
            }
            return Vector512.Sum((t0 + t1) + (t2 + t3));
        }

        /// <summary>The largest element (negative infinity when there is none)</summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public static float Max(float* x, nint n)
        {
            var low = Vector512.Create(float.NegativeInfinity);
            Vector512<float> m0 = low, m1 = low;
            nint i = 0;
            for (; i <= n - 2 * Width; i += 2 * Width) {
                m0 = Vector512.Max(m0, Vector512.Load(x + i));
                m1 = Vector512.Max(m1, Vector512.Load(x + i + Width));
            }
            for (; i <= n - Width; i += Width)
                m0 = Vector512.Max(m0, Vector512.Load(x + i));
            if (i < n)
                m1 = Vector512.Max(m1, Avx512F.MaskLoad(x + i, TailMask(n - i), low));

            // 16 -> 8 -> 4 -> 2 -> 1
            var m = Vector512.Max(m0, m1);
            var m256 = Vector256.Max(m.GetLower(), m.GetUpper());
            var m128 = Vector128.Max(m256.GetLower(), m256.GetUpper());
            m128 = Vector128.Max(m128, Vector128.Shuffle(m128, Vector128.Create(2, 3, 0, 1)));
            return MathF.Max(m128.ToScalar(), m128.GetElement(1));
        }

        /// <summary>True when no element is NaN or infinite</summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public static bool IsEntirelyFinite(float* x, nint n)
        {
            nint i = 0;
            for (; i <= n - Width; i += Width) {
                if (!Vector512.EqualsAll(Vector512.IsFinite(Vector512.Load(x + i)).AsInt32(), Vector512<int>.AllBitsSet))
                    return false;
            }
            if (i < n) {
                var tail = Avx512F.MaskLoad(x + i, TailMask(n - i), Vector512<float>.Zero);
                if (!Vector512.EqualsAll(Vector512.IsFinite(tail).AsInt32(), Vector512<int>.AllBitsSet))
                    return false;
            }
            return true;
        }

        /// <summary>The three sums a cosine distance is made of, in one pass</summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public static (float XY, float XX, float YY) DotAndNorms(float* x, float* y, nint n)
        {
            Vector512<float> xy = Vector512<float>.Zero, xx = xy, yy = xy, xy2 = xy, xx2 = xy, yy2 = xy;
            nint i = 0;
            for (; i <= n - 2 * Width; i += 2 * Width) {
                var a = Vector512.Load(x + i);
                var b = Vector512.Load(y + i);
                xy = Vector512.FusedMultiplyAdd(a, b, xy);
                xx = Vector512.FusedMultiplyAdd(a, a, xx);
                yy = Vector512.FusedMultiplyAdd(b, b, yy);
                a = Vector512.Load(x + i + Width);
                b = Vector512.Load(y + i + Width);
                xy2 = Vector512.FusedMultiplyAdd(a, b, xy2);
                xx2 = Vector512.FusedMultiplyAdd(a, a, xx2);
                yy2 = Vector512.FusedMultiplyAdd(b, b, yy2);
            }
            for (; i < n; i += Width) {
                // a zero outside the mask adds nothing to any of the three sums
                var left = n - i;
                var mask = left >= Width ? Vector512<float>.AllBitsSet : TailMask(left);
                var a = Avx512F.MaskLoad(x + i, mask, Vector512<float>.Zero);
                var b = Avx512F.MaskLoad(y + i, mask, Vector512<float>.Zero);
                xy = Vector512.FusedMultiplyAdd(a, b, xy);
                xx = Vector512.FusedMultiplyAdd(a, a, xx);
                yy = Vector512.FusedMultiplyAdd(b, b, yy);
            }
            return (Vector512.Sum(xy + xy2), Vector512.Sum(xx + xx2), Vector512.Sum(yy + yy2));
        }

        /// <summary>
        /// The number of threads for <paramref name="n"/> elements when each thread should get at least <paramref name="grain"/>
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static int TaskCount(long n, int grain, int threads) => threads <= 1 ? 1 : (int)Math.Max(1, Math.Min(threads, n / grain));

        /// <summary>
        /// Elements a task when <paramref name="n"/> elements are split over <paramref name="tasks"/> tasks: a whole number of
        /// vectors, and the tasks together cover every element. The division rounds UP before the size is made whole vectors:
        /// rounded down, a share that is already whole vectors (1,048,577 elements over 2 tasks: 524,288 each) left the last
        /// elements to no task.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static nint ChunkSize(nint n, int tasks) => ((n + tasks - 1) / tasks + Width - 1) & ~(nint)(Width - 1);

        static long _parallelRuns;

        /// <summary>
        /// How often work was handed to other threads since the process started. Every split of this provider goes through
        /// <see cref="For"/>, so a count that stands still shows that the work stayed on the calling thread.
        /// </summary>
        public static long ParallelRuns => Interlocked.Read(ref _parallelRuns);

        /// <summary>Runs body(0) .. body(tasks - 1), on the calling thread when there is one task</summary>
        public static void For(int tasks, int threads, Action<int> body)
        {
            if (tasks <= 1)
                body(0);
            else {
                Interlocked.Increment(ref _parallelRuns);
                Parallel.For(0, tasks, new ParallelOptions { MaxDegreeOfParallelism = threads }, body);
            }
        }

        /// <summary>r = op(x) over spans, split across threads when large</summary>
        public static void Run<TOp>(ReadOnlySpan<float> x, Span<float> r, TOp op, int threads, int grain) where TOp : struct, IUnaryOp
        {
            nint n = x.Length;
            if (r.Length != n)
                throw new ArgumentException("Segments were different sizes");
            if (n == 0)
                return;

            fixed (float* xf = x)
            fixed (float* rf = r) {
                var tasks = TaskCount(n, grain, threads);
                if (tasks == 1) {
                    Unary(xf, rf, n, op);
                    return;
                }

                // whole vectors per thread; the pointers are copied because a fixed local cannot be captured
                float* xp = xf, rp = rf;
                var chunk = ChunkSize(n, tasks);
                For(tasks, threads, t => {
                    var start = t * chunk;
                    var length = Math.Min(chunk, n - start);
                    if (length > 0)
                        Unary(xp + start, rp + start, length, op);
                });
            }
        }

        /// <summary>r = op(x, y) over spans, split across threads when large</summary>
        public static void Run<TOp>(ReadOnlySpan<float> x, ReadOnlySpan<float> y, Span<float> r, TOp op, int threads, int grain) where TOp : struct, IBinaryOp
        {
            nint n = x.Length;
            if (y.Length != n || r.Length != n)
                throw new ArgumentException("Segments were different sizes");
            if (n == 0)
                return;

            fixed (float* xf = x)
            fixed (float* yf = y)
            fixed (float* rf = r) {
                var tasks = TaskCount(n, grain, threads);
                if (tasks == 1) {
                    Binary(xf, yf, rf, n, op);
                    return;
                }

                float* xp = xf, yp = yf, rp = rf;
                var chunk = ChunkSize(n, tasks);
                For(tasks, threads, t => {
                    var start = t * chunk;
                    var length = Math.Min(chunk, n - start);
                    if (length > 0)
                        Binary(xp + start, yp + start, rp + start, length, op);
                });
            }
        }

        /// <summary>The sum of what op folds in, over a span. One thread: the order of the additions never changes</summary>
        public static float Sum<TOp>(ReadOnlySpan<float> x, TOp op) where TOp : struct, IReduceOp
        {
            fixed (float* xf = x)
                return Reduce(xf, x.Length, op);
        }

        /// <summary>The sum of what op folds in, over a pair of spans</summary>
        public static float Sum<TOp>(ReadOnlySpan<float> x, ReadOnlySpan<float> y, TOp op) where TOp : struct, IReduce2Op
        {
            if (x.Length != y.Length)
                throw new ArgumentException("Segments were different sizes");
            fixed (float* xf = x)
            fixed (float* yf = y)
                return Reduce(xf, yf, x.Length, op);
        }
    }
}
