using System;
using System.Linq;
using BrightData.UnitTests.Helper;
using AwesomeAssertions;
using Xunit;

namespace BrightData.UnitTests
{
    /// <summary>
    /// The default provider's faster routes give the SAME values, bit for bit, as the routes they replaced: the multiply that turns its
    /// left matrix inside its parallel tasks, the RELU family a vector at a time, and the row and column operations a column at a time.
    /// </summary>
    public class SpeedupTests : CpuBase
    {
        static float[] Values(int size, int seed)
        {
            var random = new Random(seed);
            var ret = new float[size];
            for (var i = 0; i < size; i++)
                ret[i] = random.NextSingle() * 4f - 2f;
            return ret;
        }

        static int[] Bits(float[] values) => values.Select(BitConverter.SingleToInt32Bits).ToArray();

        IMatrix<float> Matrix(int rows, int columns, float[] values) => _cpu.CreateMatrix((uint)rows, (uint)columns, _cpu.CreateSegment((float[])values.Clone()));

        [Theory]
        [InlineData(100, 50, 20)]   // below 256 rows: the whole matrix is transposed first, as before
        [InlineData(256, 33, 7)]
        [InlineData(257, 9, 1)]
        [InlineData(259, 16, 4)]
        [InlineData(300, 8, 40)]
        [InlineData(650, 1285, 256)]
        [InlineData(1000, 70, 5)]
        [InlineData(3350, 300, 130)]
        [InlineData(4099, 37, 33)]
        [InlineData(256, 128, 32)]      // just large enough on every count for the blockwise route
        [InlineData(512, 64, 16)]
        [InlineData(256, 127, 32)]      // a left matrix just too small for it
        [InlineData(511, 64, 16)]       // a result just too small to be split across threads
        [InlineData(300, 200, 2048)]    // the widest result of the blockwise route
        [InlineData(300, 200, 2049)]    // and one wider
        public void MultiplyIsTheMultiplyOfTheTransposedMatrix(int rows, int shared, int columns)
        {
            using var a = Matrix(rows, shared, Values(rows * shared, 1));
            using var b = Matrix(shared, columns, Values(shared * columns, 2));

            // what Multiply did before: transpose the left matrix, then the kernel on contiguous rows
            using var transposed = a.Transpose();
            using var expected = transposed.TransposeThisAndMultiply(b);
            using var actual = a.Multiply(b);

            actual.RowCount.Should().Be((uint)rows);
            actual.ColumnCount.Should().Be((uint)columns);
            Bits(actual.Segment.ToNewArray()).Should().Equal(Bits(expected.Segment.ToNewArray()));
        }

        [Theory]
        [InlineData(300, 40, 70)]
        [InlineData(1000, 64, 130)]
        public void TransposeAndMultiplyIsUnchanged(int rows, int shared, int columns)
        {
            // a * b^T through Multiply on the transposed b
            using var a = Matrix(rows, shared, Values(rows * shared, 3));
            using var b = Matrix(columns, shared, Values(columns * shared, 4));
            using var aTransposed = a.Transpose();
            using var bTransposed = b.Transpose();
            using var expected = aTransposed.TransposeThisAndMultiply(bTransposed);
            using var actual = a.TransposeAndMultiply(b);
            Bits(actual.Segment.ToNewArray()).Should().Equal(Bits(expected.Segment.ToNewArray()));
        }

        [Theory]
        [InlineData(1, 1)]
        [InlineData(1, 9)]
        [InlineData(9, 1)]
        [InlineData(3, 5)]
        [InlineData(8, 8)]
        [InlineData(9, 17)]
        [InlineData(70, 33)]
        [InlineData(257, 1285)]
        [InlineData(1300, 500)]     // large enough to be spread over the thread pool
        public void TransposeMovesEveryValue(int rows, int columns)
        {
            var values = Values(rows * columns, rows + columns);
            using var matrix = Matrix(rows, columns, values);
            using var transposed = matrix.Transpose();
            transposed.RowCount.Should().Be((uint)columns);
            transposed.ColumnCount.Should().Be((uint)rows);

            // value (i, j), at j * rows + i, lies at (j, i) of the transpose: i * columns + j
            var wanted = new float[rows * columns];
            for (var j = 0; j < columns; j++)
                for (var i = 0; i < rows; i++)
                    wanted[i * columns + j] = values[j * rows + i];
            Bits(transposed.Segment.ToNewArray()).Should().Equal(Bits(wanted));
        }

        [Theory]
        [InlineData(4, 4)]          // the single thread route
        [InlineData(300, 40)]       // the multiply that turns its left matrix in its tasks (256 rows and more)
        [InlineData(1300, 500)]     // the transpose spread over the thread pool
        public void ASegmentShorterThanTheShapeIsRefused(int rows, int columns)
        {
            // a matrix is made from a shape and a segment that nothing compares: half the values the shape needs
            using var tooShort = _cpu.CreateMatrix((uint)rows, (uint)columns, _cpu.CreateSegment(Values(rows * columns / 2, 5)));
            using var right = Matrix(columns, 3, Values(columns * 3, 6));
            using var left = Matrix(3, rows, Values(3 * rows, 7));
            using var sameRows = Matrix(rows, 3, Values(rows * 3, 8));

            // refused before any pointer runs past the end of the segment
            Assert.Throws<ArgumentException>(() => tooShort.Transpose());
            Assert.Throws<ArgumentException>(() => tooShort.Multiply(right));
            Assert.Throws<ArgumentException>(() => left.Multiply(tooShort));
            Assert.Throws<ArgumentException>(() => tooShort.TransposeThisAndMultiply(sameRows));
            Assert.Throws<ArgumentException>(() => sameRows.TransposeThisAndMultiply(tooShort));
        }

        [Fact]
        public void RowAndColumnOperationsStayInsideAShortSegment()
        {
            // a pooled segment of 600 values lies in a longer array (the pool hands out 1,024). A 40 x 25 matrix - 1,000 values by its
            // shape - fits that array, but not the segment
            const int Rows = 40, Columns = 25, Size = 600;
            const float Marker = -12345.5f;
            var values = Values(Size, 11);
            float[] perColumn = Values(Columns, 12), perRow = Values(Rows, 13);

            void Check(Action<IMatrix<float>, IReadOnlyNumericSegment<float>> operation, float[] other, Func<float, int, int, float> expected)
            {
                var segment = _cpu.CreateSegment(Size, false);
                segment.CopyFrom(values);
                var (array, offset, stride) = segment.GetUnderlyingArray();
                array.Should().NotBeNull();
                stride.Should().Be(1u);
                array!.Length.Should().BeGreaterThanOrEqualTo((int)offset + Rows * Columns);
                for (var i = (int)offset + Size; i < array.Length; i++)
                    array[i] = Marker;

                using var matrix = _cpu.CreateMatrix(Rows, Columns, segment);
                using var otherValues = _cpu.CreateSegment(other);
                operation(matrix, otherValues);

                // nothing beyond the segment was written
                for (var i = (int)offset + Size; i < array.Length; i++)
                    array[i].Should().Be(Marker);

                // and the segment's own values changed as they always did: value n lies in row n % rows of column n / rows
                var actual = segment.ToNewArray();
                var wanted = new float[Size];
                for (var n = 0; n < Size; n++)
                    wanted[n] = expected(values[n], n % Rows, n / Rows);
                Bits(actual).Should().Equal(Bits(wanted));
            }

            Check((matrix, x) => matrix.AddToEachRow(x), perColumn, (value, _, column) => value + perColumn[column]);
            Check((matrix, x) => matrix.AddToEachColumn(x), perRow, (value, row, _) => value + perRow[row]);
            Check((matrix, x) => matrix.MultiplyEachRowWith(x), perColumn, (value, _, column) => value * perColumn[column]);
            Check((matrix, x) => matrix.MultiplyEachColumnWith(x), perRow, (value, row, _) => value * perRow[row]);
        }

        [Fact]
        public void AShapeWhoseSizeWrapsRoundIsRefused()
        {
            // 65,536 x 65,537 values are 65,536 more than 32 bits count: the matrix's size reads 65,536, and its segment has just that many
            const int Wrapped = 65536;
            using var tooLarge = _cpu.CreateMatrix(Wrapped, Wrapped + 1, _cpu.CreateSegment(Values(Wrapped, 5)));
            tooLarge.TotalSize.Should().Be(Wrapped);
            using var right = Matrix(Wrapped + 1, 1, Values(Wrapped + 1, 6));
            using var left = Matrix(1, Wrapped, Values(Wrapped, 7));
            using var sameRows = Matrix(Wrapped, 1, Values(Wrapped, 8));

            // refused by the size its two counts give, before any pointer runs past the end of the segment
            Assert.Throws<ArgumentException>(() => tooLarge.Transpose());
            Assert.Throws<ArgumentException>(() => tooLarge.Multiply(right));
            Assert.Throws<ArgumentException>(() => left.Multiply(tooLarge));
            Assert.Throws<ArgumentException>(() => tooLarge.TransposeThisAndMultiply(sameRows));
            Assert.Throws<ArgumentException>(() => sameRows.TransposeThisAndMultiply(tooLarge));
        }

        [Fact]
        public void AResultWhoseSizeWrapsRoundIsRefused()
        {
            // 65,536 x 65,536 values count as zero in 32 bits: no result is made that small and then written in full
            const int Side = 65536;
            using var column = Matrix(Side, 1, Values(Side, 1));
            using var row = Matrix(1, Side, Values(Side, 2));
            Assert.Throws<ArgumentException>(() => column.Multiply(row));
            Assert.Throws<ArgumentException>(() => column.TransposeAndMultiply(column));
            Assert.Throws<ArgumentException>(() => row.TransposeThisAndMultiply(row));
        }

        [Theory]
        [InlineData(2100, 600)]
        [InlineData(33, 16)]
        public void ValuesFromTheMatrixItselfAreReadAsTheyWere(int rows, int columns)
        {
            var values = Values(rows * columns, 31);
            var firstColumn = values[..rows];

            // the matrix's own first column as the values, against a copy of that column
            float[] Run(bool copied, Action<IMatrix<float>, IReadOnlyNumericSegment<float>> operation)
            {
                using var matrix = Matrix(rows, columns, values);
                using var copy = _cpu.CreateSegment((float[])firstColumn.Clone());
                operation(matrix, copied ? copy : matrix.GetColumn(0));
                return matrix.Segment.ToNewArray();
            }

            Action<IMatrix<float>, IReadOnlyNumericSegment<float>>[] operations = [
                (matrix, column) => matrix.AddToEachColumn(column),
                (matrix, column) => matrix.MultiplyEachColumnWith(column),
                (matrix, column) => matrix.AddToEachRow(column),
                (matrix, column) => matrix.MultiplyEachRowWith(column)
            ];
            foreach (var operation in operations)
                Bits(Run(false, operation)).Should().Equal(Bits(Run(true, operation)));
        }

        [Fact]
        public void ATransposeIsTheProvidersOwnKindOfMatrix()
        {
            using var matrix = Matrix(9, 17, Values(9 * 17, 9));
            using var transposed = matrix.Transpose();
            transposed.GetType().Should().Be(matrix.GetType());
        }

        [Theory]
        [InlineData(1)]
        [InlineData(7)]
        [InlineData(8)]
        [InlineData(9)]
        [InlineData(31)]
        [InlineData(64)]
        [InlineData(1000)]
        [InlineData(100003)]
        public void ReluFamilyGivesTheScalarValues(int size)
        {
            var values = Values(size, size);
            float[] special = [0f, -0f, float.NaN, float.PositiveInfinity, float.NegativeInfinity, float.Epsilon, -float.Epsilon, float.MaxValue, float.MinValue];
            for (var i = 0; i < special.Length && i < size; i++)
                values[size - 1 - i] = special[i];
            if (size > 20)
                Array.Copy(special, values, special.Length);

            using var segment = _cpu.CreateSegment(values);
            using (var relu = _cpu.Relu(segment))
                Bits(relu.ToNewArray()).Should().Equal(Bits(values.Select(ExtensionMethods.Relu).ToArray()));
            using (var derivative = _cpu.ReluDerivative(segment))
                Bits(derivative.ToNewArray()).Should().Equal(Bits(values.Select(ExtensionMethods.ReluDerivative).ToArray()));
            using (var leaky = _cpu.LeakyRelu(segment))
                Bits(leaky.ToNewArray()).Should().Equal(Bits(values.Select(ExtensionMethods.LeakyRelu).ToArray()));
            using (var derivative = _cpu.LeakyReluDerivative(segment))
                Bits(derivative.ToNewArray()).Should().Equal(Bits(values.Select(ExtensionMethods.LeakyReluDerivative).ToArray()));
        }

        // zeroes of both signs, values whose products underflow or overflow, and what is not a number
        static readonly float[] Special = [0f, -0f, float.NaN, float.PositiveInfinity, float.NegativeInfinity, float.Epsilon, -float.Epsilon, float.MaxValue, float.MinValue, 1e-30f, -1e-30f, -1f];

        static float[] ValuesWithSpecial(int size, int seed)
        {
            var values = Values(size, seed);
            for (var i = 0; i < Special.Length && i < size; i++)
                values[(i * 7 + seed) % size] = Special[i];
            return values;
        }

        [Theory]
        [InlineData(1, 1)]
        [InlineData(7, 5)]
        [InlineData(8, 8)]
        [InlineData(9, 33)]
        [InlineData(100, 12)]
        [InlineData(256, 4096)]     // a wide result, split across threads
        [InlineData(4097, 70)]
        [InlineData(40000, 3)]      // fewer columns than tasks would like
        public void AColumnTimesARowIsTheKernelsProduct(int rows, int columns)
        {
            var columnValues = ValuesWithSpecial(rows, 3);
            var rowValues = ValuesWithSpecial(columns, 4);
            using var a = Matrix(rows, 1, columnValues);
            using var b = Matrix(1, columns, rowValues);

            // the kernel on the transposed column: every value one product added to a sum that starts at zero
            using var transposed = a.Transpose();
            using var expected = transposed.TransposeThisAndMultiply(b);
            using var actual = a.Multiply(b);

            actual.RowCount.Should().Be((uint)rows);
            actual.ColumnCount.Should().Be((uint)columns);
            Bits(actual.Segment.ToNewArray()).Should().Equal(Bits(expected.Segment.ToNewArray()));

            // and value by value: a product of minus zero comes out as plus zero
            var values = actual.Segment.ToNewArray();
            for (var j = 0; j < columns; j += Math.Max(1, columns / 7))
                for (var i = 0; i < rows; i += Math.Max(1, rows / 11))
                    BitConverter.SingleToInt32Bits(values[j * rows + i]).Should().Be(BitConverter.SingleToInt32Bits(columnValues[i] * rowValues[j] + 0f));
        }

        [Theory]
        [InlineData(1, 1)]
        [InlineData(3, 5)]
        [InlineData(9, 17)]
        [InlineData(64, 256)]
        [InlineData(65, 64)]
        [InlineData(100, 63)]
        [InlineData(256, 1024)]
        [InlineData(700, 40)]
        [InlineData(1, 200)]
        [InlineData(200, 1)]
        public void RowAndColumnSumsAreTheSumsOfEachRowAndColumn(int rows, int columns)
        {
            using var matrix = Matrix(rows, columns, ValuesWithSpecial(rows * columns, rows + columns));
            using var plain = Matrix(rows, columns, Values(rows * columns, rows));
            foreach (var m in new[] { matrix, plain }) {
                // what the sums were before: every row and every column summed on its own
                var expectedRows = m.AllRowsAsReadOnly(false).Select(row => row.Sum()).ToArray();
                var expectedColumns = m.AllColumnsAsReadOnly(false).Select(column => column.Sum()).ToArray();

                using var rowSums = m.RowSums();
                using var columnSums = m.ColumnSums();
                rowSums.Size.Should().Be((uint)rows);
                columnSums.Size.Should().Be((uint)columns);
                Bits(rowSums.Segment.ToNewArray()).Should().Equal(Bits(expectedRows));
                Bits(columnSums.Segment.ToNewArray()).Should().Equal(Bits(expectedColumns));
            }
        }

        [Theory]
        [InlineData(1, 1)]
        [InlineData(3, 5)]
        [InlineData(9, 17)]
        [InlineData(16, 8)]
        [InlineData(700, 40)]
        public void RowAndColumnOperationsGiveTheValueByValueResult(int rows, int columns)
        {
            var values = Values(rows * columns, rows);
            float[] perColumn = Values(columns, 20), perRow = Values(rows, 21);
            using var columnValues = _cpu.CreateSegment(perColumn);
            using var rowValues = _cpu.CreateSegment(perRow);

            void Check(Action<IMatrix<float>> operation, Func<float, int, int, float> expected)
            {
                using var matrix = Matrix(rows, columns, values);
                operation(matrix);
                var wanted = new float[rows * columns];
                for (var j = 0; j < columns; j++)
                    for (var i = 0; i < rows; i++)
                        wanted[j * rows + i] = expected(values[j * rows + i], i, j);
                Bits(matrix.Segment.ToNewArray()).Should().Equal(Bits(wanted));
            }
            Check(matrix => matrix.AddToEachRow(columnValues), (v, _, j) => v + perColumn[j]);
            Check(matrix => matrix.AddToEachColumn(rowValues), (v, i, _) => v + perRow[i]);
            Check(matrix => matrix.MultiplyEachRowWith(columnValues), (v, _, j) => v * perColumn[j]);
            Check(matrix => matrix.MultiplyEachColumnWith(rowValues), (v, i, _) => v * perRow[i]);
        }
    }
}
