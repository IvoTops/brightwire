using System;
using System.IO;
using System.Numerics;
using System.Threading.Tasks;
using BrightWire.ExecutionGraph.Node.Transformer;
using BrightData;
using BrightData.Helper;
using BrightData.LinearAlgebra;
using BrightWire.ExecutionGraph.Node.Layer;

namespace BrightWire.ExecutionGraph.Node.Ensemble
{
    /// <summary>
    /// A matrix that an ensemble node trains, with the optimiser made for it. A part of the node (not wired into the graph): the
    /// node hands the matrix's error to the learning context under the part, which applies it. A node has only two kinds of error
    /// (weight and bias); the ensemble nodes train three or four matrices each.
    /// </summary>
    internal sealed class TrainedMatrix : NodeBase
    {
        readonly IMatrix<float> _values;
        readonly IGradientDescentOptimisation _updater;
        IDisposable[] _ownedOptimisers;

        /// <param name="factory">Graph factory</param>
        /// <param name="values">The matrix: the part's own from now on</param>
        /// <param name="isWeight">True for the kind of optimiser a layer's weights get, false for the kind its bias gets</param>
        public TrainedMatrix(GraphFactory factory, IMatrix<float> values, bool isWeight) : base(null)
        {
            _values = values;
            _updater = isWeight
                ? factory.CreateWeightUpdater(values, out _ownedOptimisers)
                : factory.CreateBiasUpdater(values, out _ownedOptimisers);
        }

        public IMatrix<float> Values => _values;

        protected override void DisposeInternal(bool isDisposing)
        {
            if (isDisposing) {
                _values.Dispose();
                FeedForward.DisposeOwned(ref _ownedOptimisers);
            }
        }

        public override void ApplyError(NodeErrorType type, ITensor<float> delta, ILearningContext context)
        {
            _updater.Update(_values, (IMatrix<float>)delta, context);
        }

        public override (NodeBase FromNode, IGraphData Output, Func<IBackpropagate>? BackProp) ForwardSingleStep(IGraphData signal, uint channel, IGraphContext context, NodeBase? source)
        {
            throw new NotSupportedException("A trained matrix is a part of another node: it is not wired into a graph");
        }
    }

    /// <summary>
    /// What the ensemble nodes share: the passes over runs of values (a column of a matrix is one run of memory: row i of column j
    /// is at j * rows + i, and a member's rows of a column are one run inside it), the draws their matrices start from, and how a
    /// saved matrix is read into a node
    /// </summary>
    internal static class EnsembleMath
    {
        /// <summary>
        /// The values of a matrix that was JUST MADE, to fill: its own memory where it has an array of a piece, otherwise a new
        /// array of zeros that TransformerMath.Store writes to it. Unlike TransformerMath.Edit nothing is read from the matrix -
        /// from device memory (CUDA) that is a download of values that are about to be overwritten. For a matrix made as zeros
        /// the values read as zeros either way; one made without is to be written whole.
        /// </summary>
        public static Span<float> Fresh(INumericSegment<float> segment, out float[]? copy)
        {
            var (array, offset, stride) = segment.GetUnderlyingArray();
            if (array != null && stride == 1) {
                copy = null;
                return array.AsSpan((int)offset, (int)segment.Size);
            }
            copy = new float[segment.Size];
            return copy;
        }

        /// <summary>
        /// <see cref="TransformerMath.Read"/> as memory, for a pass that runs on several threads (a span cannot go into a lambda):
        /// the segment's own memory where it has an array of a piece, a copy otherwise
        /// </summary>
        public static ReadOnlyMemory<float> ReadMemory(INumericSegment<float> segment)
        {
            var (array, offset, stride) = segment.GetUnderlyingArray();
            if (array != null && stride == 1)
                return array.AsMemory((int)offset, (int)segment.Size);
            return segment.ToNewArray();
        }

        /// <summary><see cref="Fresh"/> as memory, for a pass that runs on several threads; <see cref="TransformerMath.Store"/> writes the copy back</summary>
        public static Memory<float> FreshMemory(INumericSegment<float> segment, out float[]? copy)
        {
            var (array, offset, stride) = segment.GetUnderlyingArray();
            if (array != null && stride == 1) {
                copy = null;
                return array.AsMemory((int)offset, (int)segment.Size);
            }
            copy = new float[segment.Size];
            return copy;
        }

        /// <summary><see cref="TransformerMath.Edit"/> as memory, for a pass that runs on several threads; <see cref="TransformerMath.Store"/> writes the copy back</summary>
        public static Memory<float> EditMemory(INumericSegment<float> segment, out float[]? copy)
        {
            var (array, offset, stride) = segment.GetUnderlyingArray();
            if (array != null && stride == 1) {
                copy = null;
                return array.AsMemory((int)offset, (int)segment.Size);
            }
            copy = segment.ToNewArray();
            return copy;
        }

        /// <summary>
        /// Below this many values a pass is run on the calling thread alone: handing it out costs more than it saves (settable for
        /// measurements: long.MaxValue runs every pass on the calling thread, as before 2026-12-02)
        /// </summary>
        internal static long MinParallelWork { get; set; } = 1 << 16;

        /// <summary>
        /// Runs body(first, last) over 0 .. count - 1 in ranges, on at most <paramref name="threads"/> threads (the provider's
        /// LinearAlgebraProvider.MaxDegreeOfParallelism) - the calling thread among them - or on the calling thread alone when one
        /// thread is allowed or the pass is small (<paramref name="work"/>, about the values it touches, under
        /// <see cref="MinParallelWork"/>). A body must write only what belongs to its own items, so the results are the same on
        /// any number of threads
        /// </summary>
        public static void For(int count, int threads, long work, Action<int, int> body)
        {
            if (count <= 0)
                return;
            if (threads <= 1 || count == 1 || work < MinParallelWork) {
                body(0, count);
                return;
            }
            // a few ranges a thread, so a slow thread is not left with a large share
            var ranges = (int)Math.Min(count, threads * 4L);
            Parallel.For(0, ranges, new ParallelOptions { MaxDegreeOfParallelism = threads }, range => {
                var first = (int)((long)count * range / ranges);
                var last = (int)((long)count * (range + 1) / ranges);
                if (last > first)
                    body(first, last);
            });
        }

        /// <summary>into = a - b, value by value</summary>
        public static void Subtract(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> into)
        {
            var i = 0;
            if (Vector.IsHardwareAccelerated) {
                for (var last = a.Length - Vector<float>.Count; i <= last; i += Vector<float>.Count)
                    (new Vector<float>(a[i..]) - new Vector<float>(b[i..])).CopyTo(into[i..]);
            }
            for (; i < a.Length; i++)
                into[i] = a[i] - b[i];
        }

        /// <summary>into = a x b, value by value</summary>
        public static void Multiply(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> into)
        {
            var i = 0;
            if (Vector.IsHardwareAccelerated) {
                for (var last = a.Length - Vector<float>.Count; i <= last; i += Vector<float>.Count)
                    (new Vector<float>(a[i..]) * new Vector<float>(b[i..])).CopyTo(into[i..]);
            }
            for (; i < a.Length; i++)
                into[i] = a[i] * b[i];
        }

        /// <summary>into = a x scale</summary>
        public static void Multiply(ReadOnlySpan<float> a, float scale, Span<float> into)
        {
            var i = 0;
            if (Vector.IsHardwareAccelerated) {
                var by = new Vector<float>(scale);
                for (var last = a.Length - Vector<float>.Count; i <= last; i += Vector<float>.Count)
                    (new Vector<float>(a[i..]) * by).CopyTo(into[i..]);
            }
            for (; i < a.Length; i++)
                into[i] = a[i] * scale;
        }

        /// <summary>into = a x scale + add</summary>
        public static void MultiplyAdd(ReadOnlySpan<float> a, float scale, float add, Span<float> into)
        {
            var i = 0;
            if (Vector.IsHardwareAccelerated) {
                var by = new Vector<float>(scale);
                var plus = new Vector<float>(add);
                for (var last = a.Length - Vector<float>.Count; i <= last; i += Vector<float>.Count)
                    (new Vector<float>(a[i..]) * by + plus).CopyTo(into[i..]);
            }
            for (; i < a.Length; i++)
                into[i] = a[i] * scale + add;
        }

        /// <summary>into += a x scale</summary>
        public static void AddScaled(ReadOnlySpan<float> a, float scale, Span<float> into)
        {
            var i = 0;
            if (Vector.IsHardwareAccelerated) {
                var by = new Vector<float>(scale);
                for (var last = a.Length - Vector<float>.Count; i <= last; i += Vector<float>.Count)
                    (new Vector<float>(into[i..]) + new Vector<float>(a[i..]) * by).CopyTo(into[i..]);
            }
            for (; i < a.Length; i++)
                into[i] += a[i] * scale;
        }

        /// <summary>into += a x b, value by value</summary>
        public static void AddProduct(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> into)
        {
            var i = 0;
            if (Vector.IsHardwareAccelerated) {
                for (var last = a.Length - Vector<float>.Count; i <= last; i += Vector<float>.Count)
                    (new Vector<float>(into[i..]) + new Vector<float>(a[i..]) * new Vector<float>(b[i..])).CopyTo(into[i..]);
            }
            for (; i < a.Length; i++)
                into[i] += a[i] * b[i];
        }

        /// <summary>into += a</summary>
        public static void Add(ReadOnlySpan<float> a, Span<float> into)
        {
            var i = 0;
            if (Vector.IsHardwareAccelerated) {
                for (var last = a.Length - Vector<float>.Count; i <= last; i += Vector<float>.Count)
                    (new Vector<float>(into[i..]) + new Vector<float>(a[i..])).CopyTo(into[i..]);
            }
            for (; i < a.Length; i++)
                into[i] += a[i];
        }

        /// <summary>The sum of a's values</summary>
        public static float Sum(ReadOnlySpan<float> a)
        {
            var i = 0;
            var sum = 0f;
            if (Vector.IsHardwareAccelerated) {
                var sums = Vector<float>.Zero;
                for (var last = a.Length - Vector<float>.Count; i <= last; i += Vector<float>.Count)
                    sums += new Vector<float>(a[i..]);
                sum = Vector.Sum(sums);
            }
            for (; i < a.Length; i++)
                sum += a[i];
            return sum;
        }

        /// <summary>The sum of a x b, value by value</summary>
        public static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
        {
            var i = 0;
            var sum = 0f;
            if (Vector.IsHardwareAccelerated) {
                var sums = Vector<float>.Zero;
                for (var last = a.Length - Vector<float>.Count; i <= last; i += Vector<float>.Count)
                    sums += new Vector<float>(a[i..]) * new Vector<float>(b[i..]);
                sum = Vector.Sum(sums);
            }
            for (; i < a.Length; i++)
                sum += a[i] * b[i];
            return sum;
        }

        /// <summary>
        /// The rows of a signal that holds <paramref name="members"/> members' rows one member after the other; throws when the
        /// rows are not a whole number a member
        /// </summary>
        public static int RowsAMember(IMatrix<float> signal, uint members, string what)
        {
            if (members == 0 || signal.RowCount % members != 0)
                throw new ArgumentException($"{what}: {signal.RowCount} rows are not the rows of {members} members one after the other");
            return (int)(signal.RowCount / members);
        }

        /// <summary>A draw between -limit and +limit</summary>
        public static float Uniform(ThreadSafeRandom random, float limit) => (2f * random.NextSingle() - 1f) * limit;

        /// <summary>A draw from the standard normal distribution</summary>
        public static float Normal(ThreadSafeRandom random)
        {
            // Box-Muller; 1 - u keeps the logarithm's argument above 0
            var u = 1.0 - random.NextDouble();
            var v = random.NextDouble();
            return (float)(Math.Sqrt(-2.0 * Math.Log(u)) * Math.Cos(2.0 * Math.PI * v));
        }

        /// <summary>
        /// A members x size matrix of scales as they start. With <paramref name="chunks"/> (their sizes add up to size) a member
        /// has ONE draw for all the values of a chunk - the values one column was embedded into start with one scale.
        /// </summary>
        public static IMatrix<float> Scales(LinearAlgebraProvider<float> lap, uint members, uint size, EnsembleScaling scaling, uint[]? chunks)
        {
            var ret = lap.CreateMatrix(members, size, false);
            var values = new float[members * size];
            if (scaling == EnsembleScaling.Ones) {
                if (chunks != null)
                    throw new ArgumentException("Scales that start as ones have no chunks");
                Array.Fill(values, 1f);
            }
            else {
                var random = lap.Context.Random;
                if (chunks != null) {
                    ulong total = 0;
                    foreach (var chunk in chunks)
                        total += chunk;
                    if (total != size)
                        throw new ArgumentException($"The chunks hold {total} values, the scales {size}");
                }
                var count = chunks?.Length ?? (int)size;
                var first = 0;
                for (var c = 0; c < count; c++) {
                    var length = chunks == null ? 1 : (int)chunks[c];
                    for (var m = 0; m < members; m++) {
                        var draw = scaling == EnsembleScaling.Normal ? Normal(random) : random.NextDouble() < 0.5 ? -1f : 1f;
                        for (var j = first; j < first + length; j++)
                            values[j * members + m] = draw;
                    }
                    first += length;
                }
            }
            ret.Segment.CopyFrom(values);
            return ret;
        }

        /// <summary>A rows x columns matrix of draws between -limit and +limit</summary>
        public static IMatrix<float> Uniform(LinearAlgebraProvider<float> lap, uint rows, uint columns, float limit)
        {
            var random = lap.Context.Random;
            var values = new float[rows * columns];
            for (var i = 0; i < values.Length; i++)
                values[i] = Uniform(random, limit);
            var ret = lap.CreateMatrix(rows, columns, false);
            ret.Segment.CopyFrom(values);
            return ret;
        }

        /// <summary>A saved matrix (the next thing in <paramref name="reader"/>), checked to be rows x columns</summary>
        public static IReadOnlyMatrix<float> Read(GraphFactory factory, BinaryReader reader, uint rows, uint columns, string what)
        {
            var ret = factory.Context.ReadMatrixFrom(reader);
            if (ret.RowCount != rows || ret.ColumnCount != columns)
                throw new InvalidDataException($"A saved {what} of {ret.RowCount} x {ret.ColumnCount} where {rows} x {columns} belongs");
            return ret;
        }
    }
}
