using BrightData.LinearAlgebra;
using CommunityToolkit.HighPerformance.Buffers;

namespace BrightData.Avx512
{
    /// <summary>
    /// A matrix of the AVX-512 provider: its three multiplications read both matrices where they lie (nothing is transposed or copied
    /// first), and the row and column operations run a vector loop over each contiguous column
    /// </summary>
    public unsafe class Avx512Matrix(INumericSegment<float> data, uint rows, uint columns, Avx512LinearAlgebraProvider lap)
        : MutableMatrix<float, Avx512LinearAlgebraProvider>(data, rows, columns, lap)
    {
        /// <summary>Values each thread should at least get in the row and column operations</summary>
        const int ParallelSize = Kernels.CheapGrain;

        delegate void MultiplyKernel(float* a, float* b, float* c);

        /// <summary>
        /// The number of values of a rows x columns shape, worked out in 64 bits. A matrix keeps its size as the 32 bit product of
        /// its two counts, which wraps round for a large shape - to a small number that a short segment seems to satisfy, or to
        /// zero, which looks like an empty matrix. A shape with more values than a span can hold is refused.
        /// </summary>
        internal static int SizeOf(uint rows, uint columns)
        {
            var size = (ulong)rows * columns;
            if (size > int.MaxValue)
                throw new ArgumentException($"A {rows} x {columns} matrix has more values than a span can hold");
            return (int)size;
        }

        /// <summary>
        /// Refuses memory that holds fewer values than a matrix's shape says, and gives the shape's number of values. A matrix is
        /// made from a shape and a segment that nothing compares, and the kernels here work on pointers by the shape alone: they
        /// must not read or write past the end.
        /// </summary>
        internal static int CheckShape(long available, uint rows, uint columns)
        {
            var needed = SizeOf(rows, columns);
            if (available < needed)
                throw new ArgumentException($"A {rows} x {columns} matrix was given memory of {available} values");
            return needed;
        }

        /// <inheritdoc />
        public override IMatrix<float> Create(INumericSegment<float> segment) => new Avx512Matrix(segment, RowCount, ColumnCount, Lap);

        /// <summary>
        /// The transpose, as a matrix of this provider (what is multiplied with it next stays on these kernels) and made within
        /// <see cref="Avx512LinearAlgebraProvider.MaxDegreeOfParallelism"/>: on the calling thread when that is 1
        /// </summary>
        public override IMatrix<float> Transpose()
        {
            var size = CheckShape(Segment.Size, RowCount, ColumnCount);
            if (size == 0)
                return Lap.CreateMatrix(ColumnCount, RowCount, true);

            var ret = Lap.CreateSegment((uint)size, false);
            try {
                nint rows = (nint)RowCount, columns = (nint)ColumnCount;
                var threads = Lap.MaxDegreeOfParallelism;
                Segment.ApplyReadOnlySpan(data => {
                    CheckShape(data.Length, RowCount, ColumnCount);
                    fixed (float* from = data)
                    fixed (float* to = Avx512LinearAlgebraProvider.SpanOf(ret)) {
                        // split over this matrix's rows, which are the result's columns: every task writes a stretch of its own
                        nint source = (nint)from, target = (nint)to;
                        var tasks = (int)Math.Min(Kernels.TaskCount(size, ParallelSize, threads), rows);
                        var perTask = (rows + tasks - 1) / tasks;
                        Kernels.For(tasks, threads, t => {
                            var first = t * perTask;
                            var last = Math.Min(rows, first + perTask);
                            if (first < last)
                                TransposeRows((float*)source, (float*)target, rows, columns, first, last);
                        });
                    }
                });
            }
            catch {
                ret.Release();
                throw;
            }
            return Lap.CreateMatrix(ColumnCount, RowCount, ret);
        }

        /// <summary>
        /// Rows first .. last - 1 of the source (rows x columns, a column after another) become columns first .. last - 1 of the
        /// target (columns x rows). A block of rows and columns at a time, so both sides stay in the cache.
        /// </summary>
        static void TransposeRows(float* source, float* target, nint rows, nint columns, nint first, nint last)
        {
            const int Block = 32;
            for (nint columnBlock = 0; columnBlock < columns; columnBlock += Block) {
                var columnEnd = Math.Min(columns, columnBlock + Block);
                for (var rowBlock = first; rowBlock < last; rowBlock += Block) {
                    var rowEnd = Math.Min(last, rowBlock + Block);
                    for (var j = columnBlock; j < columnEnd; j++) {
                        var from = source + j * rows;
                        for (var i = rowBlock; i < rowEnd; i++)
                            target[i * columns + j] = from[i];
                    }
                }
            }
        }

        /// <summary>A new rows x columns matrix filled by the kernel from this matrix's and the other's memory</summary>
        IMatrix<float> Product(IMatrix<float> other, uint rows, uint columns, MultiplyKernel kernel)
        {
            // every size from its two counts, in 64 bits: the result's too, which would be made too small if its size wrapped round
            var size = SizeOf(rows, columns);
            var thisSize = CheckShape(Segment.Size, RowCount, ColumnCount);
            var otherSize = CheckShape(other.Segment.Size, other.RowCount, other.ColumnCount);
            if (size == 0 || thisSize == 0 || otherSize == 0)
                return Lap.CreateMatrix(rows, columns, true);

            var ret = Lap.CreateSegment((uint)size, false);
            try {
                Segment.ApplyReadOnlySpans(other.Segment, (a, b) => {
                    CheckShape(a.Length, RowCount, ColumnCount);
                    CheckShape(b.Length, other.RowCount, other.ColumnCount);
                    fixed (float* ap = a)
                    fixed (float* bp = b)
                    fixed (float* cp = Avx512LinearAlgebraProvider.SpanOf(ret))
                        kernel(ap, bp, cp);
                });
            }
            catch {
                ret.Release();
                throw;
            }
            return Lap.CreateMatrix(rows, columns, ret);
        }

        /// <inheritdoc />
        public override IMatrix<float> Multiply(IMatrix<float> other)
        {
            if (ColumnCount != other.RowCount)
                throw new ArgumentException("Matrix sizes do not agree");

            // this: m x k, other: k x n as stored
            nint m = (nint)RowCount, k = (nint)ColumnCount, n = (nint)other.ColumnCount;
            var threads = Lap.MaxDegreeOfParallelism;
            return Product(other, RowCount, other.ColumnCount, (a, b, c) => Gemm.Multiply(a, m, b, 1, k, c, m, n, k, threads));
        }

        /// <inheritdoc />
        public override IMatrix<float> TransposeAndMultiply(IMatrix<float> other)
        {
            if (ColumnCount != other.ColumnCount)
                throw new ArgumentException("Matrix sizes do not agree");

            // this: m x k, other: n x k as stored, so value (p, j) of its transpose lies at b[j + p * n]
            nint m = (nint)RowCount, k = (nint)ColumnCount, n = (nint)other.RowCount;
            var threads = Lap.MaxDegreeOfParallelism;
            return Product(other, RowCount, other.RowCount, (a, b, c) => Gemm.Multiply(a, m, b, n, 1, c, m, n, k, threads));
        }

        /// <inheritdoc />
        public override IMatrix<float> TransposeThisAndMultiply(IMatrix<float> other)
        {
            if (RowCount != other.RowCount)
                throw new ArgumentException("Matrix sizes do not agree");

            // this: k x m, other: k x n: every value a dot product of two contiguous columns
            nint k = (nint)RowCount, m = (nint)ColumnCount, n = (nint)other.ColumnCount;
            var threads = Lap.MaxDegreeOfParallelism;
            return Product(other, ColumnCount, other.ColumnCount, (a, b, c) => Gemm.MultiplyTransposed(a, b, c, m, n, k, threads));
        }

        /// <summary>Works on columns first .. last - 1 of the matrix's data, with the values of a segment</summary>
        delegate void ColumnRange(float* data, float* values, int first, int last);

        /// <summary>
        /// Runs the callback over all columns of this matrix, in place, split across threads when the matrix is large.
        /// The segment (at least count values) is passed as a pointer. Values that lie in this matrix's own memory (one of its
        /// columns, say) are copied first, so every column is changed with the values as they were: read where they lie, the
        /// result would depend on which column a thread changed first.
        /// </summary>
        void ForEachColumn(IReadOnlyNumericSegment<float> segment, uint count, ColumnRange columns)
        {
            if (segment.Size < count)
                throw new ArgumentException($"Expected a segment of at least {count} values");
            var size = CheckShape(Segment.Size, RowCount, ColumnCount);
            if (size == 0)
                return;

            var temp = SpanOwner<float>.Empty;
            var wasTempUsed = false;
            try {
                var values = segment.GetSpan(ref temp, out wasTempUsed);
                if (values.Length < count)
                    throw new ArgumentException($"Expected memory of at least {count} values");
                fixed (float* valuesPtr = values) {
                    var v = (nint)valuesPtr;
                    var valuesEnd = v + (nint)count * sizeof(float);
                    var threads = Lap.MaxDegreeOfParallelism;
                    var columnCount = (int)ColumnCount;
                    Segment.ApplySpan(true, data => {
                        CheckShape(data.Length, RowCount, ColumnCount);
                        fixed (float* dataPtr = data) {
                            var d = (nint)dataPtr;
                            var dataEnd = d + (nint)size * sizeof(float);
                            var copy = v < dataEnd && d < valuesEnd ? System.Buffers.ArrayPool<float>.Shared.Rent((int)count) : null;
                            try {
                                if (copy != null)
                                    new ReadOnlySpan<float>((float*)v, (int)count).CopyTo(copy);
                                fixed (float* copyPtr = copy) {
                                    var from = copy is null ? v : (nint)copyPtr;
                                    var tasks = Math.Min(Kernels.TaskCount(size, ParallelSize, threads), columnCount);
                                    var perTask = (columnCount + tasks - 1) / tasks;
                                    Kernels.For(tasks, threads, t => {
                                        var first = t * perTask;
                                        var last = Math.Min(columnCount, first + perTask);
                                        if (first < last)
                                            columns((float*)d, (float*)from, first, last);
                                    });
                                }
                            }
                            finally {
                                if (copy != null)
                                    System.Buffers.ArrayPool<float>.Shared.Return(copy);
                            }
                        }
                    });
                }
            }
            finally {
                if (wasTempUsed)
                    temp.Dispose();
            }
        }

        /// <inheritdoc />
        public override void AddToEachRow(IReadOnlyNumericSegment<float> segment)
        {
            // value k of the segment is added to the whole of column k
            nint rows = (nint)RowCount;
            ForEachColumn(segment, ColumnCount, (data, values, first, last) => {
                for (var j = first; j < last; j++) {
                    var column = data + j * rows;
                    Kernels.Unary(column, column, rows, new AddScalarOp(values[j]));
                }
            });
        }

        /// <inheritdoc />
        public override void AddToEachColumn(IReadOnlyNumericSegment<float> segment)
        {
            // the segment is added to every column
            nint rows = (nint)RowCount;
            ForEachColumn(segment, RowCount, (data, values, first, last) => {
                for (var j = first; j < last; j++) {
                    var column = data + j * rows;
                    Kernels.Binary(column, values, column, rows, new AddOp());
                }
            });
        }

        /// <inheritdoc />
        public override void MultiplyEachRowWith(IReadOnlyNumericSegment<float> segment)
        {
            nint rows = (nint)RowCount;
            ForEachColumn(segment, ColumnCount, (data, values, first, last) => {
                for (var j = first; j < last; j++) {
                    var column = data + j * rows;
                    Kernels.Unary(column, column, rows, new MultiplyScalarOp(values[j]));
                }
            });
        }

        /// <inheritdoc />
        public override void MultiplyEachColumnWith(IReadOnlyNumericSegment<float> segment)
        {
            nint rows = (nint)RowCount;
            ForEachColumn(segment, RowCount, (data, values, first, last) => {
                for (var j = first; j < last; j++) {
                    var column = data + j * rows;
                    Kernels.Binary(column, values, column, rows, new MultiplyOp());
                }
            });
        }

        /// <inheritdoc />
        public override IVector<float> ColumnSums()
        {
            var size = CheckShape(Segment.Size, RowCount, ColumnCount);
            var ret = Lap.CreateSegment(ColumnCount, true);
            if (size > 0) {
                nint rows = (nint)RowCount, columns = (nint)ColumnCount;
                Segment.ApplyReadOnlySpan(data => {
                    CheckShape(data.Length, RowCount, ColumnCount);
                    fixed (float* dataPtr = data)
                    fixed (float* sums = Avx512LinearAlgebraProvider.SpanOf(ret)) {
                        for (nint j = 0; j < columns; j++)
                            sums[j] = Kernels.Reduce(dataPtr + j * rows, rows, new SumOp());
                    }
                });
            }
            return Lap.CreateVector(ret);
        }

        /// <inheritdoc />
        public override IVector<float> RowSums()
        {
            var size = CheckShape(Segment.Size, RowCount, ColumnCount);
            var ret = Lap.CreateSegment(RowCount, true);
            if (size > 0) {
                // column after column added into the totals
                nint rows = (nint)RowCount, columns = (nint)ColumnCount;
                Segment.ApplyReadOnlySpan(data => {
                    CheckShape(data.Length, RowCount, ColumnCount);
                    fixed (float* dataPtr = data)
                    fixed (float* sums = Avx512LinearAlgebraProvider.SpanOf(ret)) {
                        for (nint j = 0; j < columns; j++)
                            Kernels.Binary(sums, dataPtr + j * rows, sums, rows, new AddOp());
                    }
                });
            }
            return Lap.CreateVector(ret);
        }
    }
}
