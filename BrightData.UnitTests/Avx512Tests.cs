using System;
using BrightData.Avx512;
using BrightData.LinearAlgebra;
using BrightData.LinearAlgebra.ReadOnly;
using BrightData.UnitTests.Helper;
using AwesomeAssertions;
using Xunit;

namespace BrightData.UnitTests
{
    /// <summary>
    /// The AVX-512 provider against the default provider (element wise operations, reductions, row and column operations) and against
    /// sums taken in double precision (the matrix products). Sizes sit around the 16 float vector, so the masked last step is used, and
    /// two are large enough to be split across threads.
    /// </summary>
    public class Avx512Tests : CpuBase
    {
        public static TheoryData<int> Sizes => [1, 2, 15, 16, 17, 31, 32, 33, 100, 255, 1000, 70001, 300017, 1200003];

        /// <summary>Rows, shared dimension, columns of a product</summary>
        public static TheoryData<int, int, int> Shapes => new() {
            { 1, 1, 1 }, { 2, 2, 2 }, { 3, 5, 7 }, { 16, 16, 16 }, { 33, 17, 9 }, { 32, 256, 8 }, { 64, 257, 12 }, { 65, 300, 13 },
            { 100, 70, 1 }, { 1, 300, 40 }, { 40, 300, 1 }, { 31, 1, 31 }, { 200, 513, 37 }, { 300, 513, 37 }, { 1000, 64, 130 }, { 37, 2100, 70 },
            { 700, 600, 90 }, { 40000, 300, 2 }, { 3, 9000, 1100 }
        };

        Avx512LinearAlgebraProvider? _avx512;
        Avx512LinearAlgebraProvider _avx => _avx512 ??= new(_context);

        public override void Dispose()
        {
            GC.SuppressFinalize(this);
            _avx512?.Dispose();
            base.Dispose();
        }

        static float[] Values(int size, int seed, float min = -2f, float max = 2f)
        {
            var random = new Random(seed);
            var ret = new float[size];
            for (var i = 0; i < size; i++)
                ret[i] = min + (max - min) * random.NextSingle();
            return ret;
        }

        static void AssertClose(float[] expected, float[] actual, float relative = 1e-5f, float absolute = 1e-6f)
        {
            actual.Length.Should().Be(expected.Length);
            for (var i = 0; i < expected.Length; i++) {
                float e = expected[i], a = actual[i];
                if (float.IsNaN(e) && float.IsNaN(a))
                    continue;

                // an infinity is right only as that same infinity: with an infinite expected value the tolerance below is infinite
                // too, and any value (the other infinity as well) would be within it
                if (float.IsInfinity(e) || float.IsInfinity(a)) {
                    if (e == a)
                        continue;
                }
                // equal covers the two zeroes
                else if (e == a || MathF.Abs(e - a) <= absolute + relative * MathF.Abs(e))
                    continue;
                Assert.Fail($"Value {i} of {expected.Length}: expected {e:R}, was {a:R}");
            }
        }

        static void AssertClose(float expected, float actual, int size) => AssertClose([expected], [actual], 2e-4f, 2e-6f * size);

        void CheckMap(int size, Func<LinearAlgebraProvider<float>, IReadOnlyNumericSegment<float>, INumericSegment<float>> operation, float min = -3f, float max = 3f, float relative = 1e-5f)
        {
            using var input = _cpu.CreateSegment(Values(size, size, min, max));
            using var expected = operation(_cpu, input);
            using var actual = operation(_avx, input);
            AssertClose(expected.ToNewArray(), actual.ToNewArray(), relative);
        }

        void CheckZip(int size, Func<LinearAlgebraProvider<float>, IReadOnlyNumericSegment<float>, IReadOnlyNumericSegment<float>, INumericSegment<float>> operation)
        {
            using var first = _cpu.CreateSegment(Values(size, size));
            using var second = _cpu.CreateSegment(Values(size, size + 1, 0.5f, 3f));
            using var expected = operation(_cpu, first, second);
            using var actual = operation(_avx, first, second);
            AssertClose(expected.ToNewArray(), actual.ToNewArray());
        }

        void CheckInPlace(int size, Action<LinearAlgebraProvider<float>, INumericSegment<float>, IReadOnlyNumericSegment<float>> operation, float[]? values = null)
        {
            values ??= Values(size, size);
            using var other = _cpu.CreateSegment(Values(size, size + 1, 0.5f, 3f));
            using var expected = _cpu.CreateSegment((float[])values.Clone());
            using var actual = _cpu.CreateSegment((float[])values.Clone());
            operation(_cpu, expected, other);
            operation(_avx, actual, other);
            AssertClose(expected.ToNewArray(), actual.ToNewArray());
        }

        void CheckReduce(int size, Func<LinearAlgebraProvider<float>, IReadOnlyNumericSegment<float>, IReadOnlyNumericSegment<float>, float> operation)
        {
            using var first = _cpu.CreateSegment(Values(size, size, -0.5f, 1.5f));
            using var second = _cpu.CreateSegment(Values(size, size + 1, -0.5f, 1.5f));
            AssertClose(operation(_cpu, first, second), operation(_avx, first, second), size);
        }

        [Avx512Fact]
        public void UseAvx512SetsTheProvider()
        {
            using var context = new BrightDataContext(null, 0);
            var lap = context.UseAvx512();
            context.LinearAlgebraProvider.Should().BeSameAs(lap);
            lap.ProviderName.Should().Be("avx512");

            using var vector = lap.CreateVector(3, true);
            using var matrix = lap.CreateMatrix(2, 2, true);
            vector.Should().BeOfType<Avx512Vector>();
            matrix.Should().BeOfType<Avx512Matrix>();
            using var sum = matrix.Add(matrix);
            sum.Should().BeOfType<Avx512Matrix>();
        }

        [Avx512Theory, MemberData(nameof(Sizes))]
        public void ElementWise(int size)
        {
            CheckMap(size, (lap, x) => lap.Abs(x));
            CheckMap(size, (lap, x) => lap.Squared(x));
            CheckMap(size, (lap, x) => lap.Add(x, 1.5f));
            CheckMap(size, (lap, x) => lap.Multiply(x, -2.5f));
            CheckMap(size, (lap, x) => lap.Sqrt(x), 0f, 10f);
            CheckMap(size, (lap, x) => lap.Sqrt(x, 0.5f), 0f, 10f);
            CheckMap(size, (lap, x) => lap.Relu(x));
            CheckMap(size, (lap, x) => lap.ReluDerivative(x));
            CheckMap(size, (lap, x) => lap.LeakyRelu(x));
            CheckMap(size, (lap, x) => lap.LeakyReluDerivative(x));
        }

        [Avx512Theory, MemberData(nameof(Sizes))]
        public void ExponentialsAndActivations(int size)
        {
            CheckMap(size, (lap, x) => lap.Exp(x), -8f, 8f);
            CheckMap(size, (lap, x) => lap.Log(x), 0.01f, 20f);
            CheckMap(size, (lap, x) => lap.Sigmoid(x), -12f, 12f);
            CheckMap(size, (lap, x) => lap.SigmoidDerivative(x), -12f, 12f);
            CheckMap(size, (lap, x) => lap.Tanh(x), -6f, 6f);
            CheckMap(size, (lap, x) => lap.Tanh(x), -0.3f, 0.3f);
            CheckMap(size, (lap, x) => lap.TanhDerivative(x), -6f, 6f);
            CheckMap(size, (lap, x) => lap.Softmax(x), -4f, 4f, 1e-3f);
        }

        [Avx512Fact]
        public void TanhIsAccurateAcrossItsRange()
        {
            float[] inputs = [
                0f, -0f, 1e-30f, 1e-8f, -1e-6f, 1e-4f, -1e-3f, 0.01f, -0.05f, 0.1f, 0.1249f, 0.125f, -0.125f, 0.1251f, 0.13f, -0.2f, 0.3f, 0.5f,
                -1f, 2f, -5f, 9f, 20f, -50f, 1000f, float.MaxValue, float.PositiveInfinity, float.NegativeInfinity, float.NaN
            ];
            using var segment = _cpu.CreateSegment(inputs);
            using var tanh = _avx.Tanh(segment);
            var actual = tanh.ToNewArray();
            var expected = new float[inputs.Length];
            for (var i = 0; i < inputs.Length; i++)
                expected[i] = (float)Math.Tanh(inputs[i]);
            AssertClose(expected, actual, 1e-6f, 0f);
        }

        [Avx512Fact]
        public void SpecialValuesFollowTheDefaultProvider()
        {
            float[] inputs = [0f, -0f, 1f, -1f, 0.005f, -0.005f, float.NaN, float.PositiveInfinity, float.NegativeInfinity, float.MaxValue, float.MinValue, float.Epsilon];
            using var segment = _cpu.CreateSegment(inputs);
            Func<LinearAlgebraProvider<float>, IReadOnlyNumericSegment<float>, INumericSegment<float>>[] operations = [
                (lap, x) => lap.Relu(x), (lap, x) => lap.ReluDerivative(x), (lap, x) => lap.LeakyRelu(x), (lap, x) => lap.LeakyReluDerivative(x),
                (lap, x) => lap.Abs(x), (lap, x) => lap.Sigmoid(x), (lap, x) => lap.Exp(x)
            ];
            foreach (var operation in operations) {
                using var expected = operation(_cpu, segment);
                using var actual = operation(_avx, segment);
                AssertClose(expected.ToNewArray(), actual.ToNewArray());
            }

            (float? Min, float? Max)[] limits = [(null, null), (-1f, null), (null, 1f), (-1f, 1f), (0.5f, 0.25f)];
            foreach (var (min, max) in limits) {
                CheckInPlace(inputs.Length, (lap, x, _) => lap.ConstrainInPlace(x, min, max), inputs);
            }
            CheckInPlace(inputs.Length, (lap, x, _) => lap.RoundInPlace(x, 0f, 1f), inputs);
            CheckInPlace(inputs.Length, (lap, x, _) => lap.L1Regularisation(x, 0.01f), inputs);
        }

        [Avx512Theory, MemberData(nameof(Sizes))]
        public void Pairs(int size)
        {
            CheckZip(size, (lap, x, y) => lap.Add(x, y));
            CheckZip(size, (lap, x, y) => lap.Add(x, y, 0.3f, -1.7f));
            CheckZip(size, (lap, x, y) => lap.Subtract(x, y));
            CheckZip(size, (lap, x, y) => lap.Subtract(x, y, 0.3f, -1.7f));
            CheckZip(size, (lap, x, y) => lap.PointwiseMultiply(x, y));
            CheckZip(size, (lap, x, y) => lap.PointwiseDivide(x, y));
        }

        [Avx512Theory, MemberData(nameof(Sizes))]
        public void InPlace(int size)
        {
            CheckInPlace(size, (lap, x, y) => lap.AddInPlace(x, y));
            CheckInPlace(size, (lap, x, y) => lap.AddInPlace(x, y, 0.9f, 0.001f));
            CheckInPlace(size, (lap, x, _) => lap.AddInPlace(x, -0.75f));
            CheckInPlace(size, (lap, x, _) => lap.MultiplyInPlace(x, 1.25f));
            CheckInPlace(size, (lap, x, y) => lap.SubtractInPlace(x, y));
            CheckInPlace(size, (lap, x, y) => lap.SubtractInPlace(x, y, 0.9f, 0.001f));
            CheckInPlace(size, (lap, x, y) => lap.PointwiseMultiplyInPlace(x, y));
            CheckInPlace(size, (lap, x, y) => lap.PointwiseDivideInPlace(x, y));
            CheckInPlace(size, (lap, x, _) => lap.ConstrainInPlace(x, -1f, 0.5f));
            CheckInPlace(size, (lap, x, _) => lap.RoundInPlace(x, -1f, 1f));
            CheckInPlace(size, (lap, x, _) => lap.L1Regularisation(x, 0.4f));
            CheckInPlace(size, (lap, x, _) => lap.L1Regularisation(x, -0.4f));
        }

        [Avx512Theory, MemberData(nameof(Sizes))]
        public void Reductions(int size)
        {
            CheckReduce(size, (lap, x, _) => lap.Sum(x));
            CheckReduce(size, (lap, x, _) => lap.Average(x));
            CheckReduce(size, (lap, x, _) => lap.L1Norm(x));
            CheckReduce(size, (lap, x, _) => lap.L2Norm(x));
            CheckReduce(size, (lap, x, _) => lap.StdDev(x, null));
            CheckReduce(size, (lap, x, _) => lap.StdDev(x, 0.25f));
            CheckReduce(size, (lap, x, y) => lap.DotProduct(x, y));
            CheckReduce(size, (lap, x, y) => lap.CosineDistance(x, y));
            CheckReduce(size, (lap, x, y) => lap.EuclideanDistance(x, y));
            CheckReduce(size, (lap, x, y) => lap.SquaredEuclideanDistance(x, y));
            CheckReduce(size, (lap, x, y) => lap.MeanSquaredDistance(x, y));
            CheckReduce(size, (lap, x, y) => lap.ManhattanDistance(x, y));
        }

        [Avx512Theory, MemberData(nameof(Sizes))]
        public void IsEntirelyFinite(int size)
        {
            var values = Values(size, size);
            using (var clean = _cpu.CreateSegment((float[])values.Clone()))
                _avx.IsEntirelyFinite(clean).Should().BeTrue();

            foreach (var index in new[] { 0, size / 2, size - 1 }) {
                foreach (var bad in new[] { float.NaN, float.PositiveInfinity, float.NegativeInfinity }) {
                    var copy = (float[])values.Clone();
                    copy[index] = bad;
                    using var segment = _cpu.CreateSegment(copy);
                    _avx.IsEntirelyFinite(segment).Should().BeFalse();
                }
            }
        }

        [Avx512Fact]
        public void DifferentSizesAreRefused()
        {
            using var three = _cpu.CreateSegment(1f, 2f, 3f);
            using var four = _cpu.CreateSegment(1f, 2f, 3f, 4f);
            FluentActions.Invoking(() => _avx.Add(three, four)).Should().Throw<ArgumentException>();
            FluentActions.Invoking(() => _avx.AddInPlace(three, four)).Should().Throw<ArgumentException>();
            FluentActions.Invoking(() => _avx.DotProduct(three, four)).Should().Throw<ArgumentException>();
        }

        [Avx512Fact]
        public void RowsOfAMatrixWork()
        {
            // a row is every seventh value of the matrix's memory: not contiguous
            using var expected = _cpu.CreateMatrix(7, 40, (i, j) => i * 100f + j);
            using var actual = expected.Clone();
            using var second = expected.GetRow(2);
            using var fifth = expected.GetRow(5);

            using (var sumCpu = _cpu.Add(second, fifth))
            using (var sumAvx = _avx.Add(second, fifth))
                AssertClose(sumCpu.ToNewArray(), sumAvx.ToNewArray());
            AssertClose(_cpu.DotProduct(second, fifth), _avx.DotProduct(second, fifth), 40);

            // in place on a row changes the matrix
            using (var row = expected.GetRow(3))
                _cpu.AddInPlace(row, fifth);
            using (var row = actual.GetRow(3))
                _avx.AddInPlace(row, fifth);
            using (var row = expected.GetRow(6))
                _cpu.MultiplyInPlace(row, 0.5f);
            using (var row = actual.GetRow(6))
                _avx.MultiplyInPlace(row, 0.5f);
            AssertClose(expected.Segment.ToNewArray(), actual.Segment.ToNewArray());
            actual[3, 4].Should().Be(304f + 504f);
        }

        IMatrix<float> Matrix(int rows, int columns, float[] values) => _avx.CreateMatrix((uint)rows, (uint)columns, _avx.CreateSegment((float[])values.Clone()));

        [Avx512Theory, MemberData(nameof(Shapes))]
        public void Multiply(int m, int k, int n)
        {
            // a: m x k, b: k x n, both column-major
            float[] a = Values(m * k, 1), b = Values(k * n, 2);
            var expected = new float[m * n];
            for (var j = 0; j < n; j++) {
                for (var i = 0; i < m; i++) {
                    var sum = 0.0;
                    for (var p = 0; p < k; p++)
                        sum += (double)a[i + p * m] * b[p + j * k];
                    expected[i + j * m] = (float)sum;
                }
            }

            using var first = Matrix(m, k, a);
            using var second = Matrix(k, n, b);
            using var product = first.Multiply(second);
            product.RowCount.Should().Be((uint)m);
            product.ColumnCount.Should().Be((uint)n);
            AssertClose(expected, product.Segment.ToNewArray(), 1e-4f, 2e-3f);
        }

        [Avx512Theory, MemberData(nameof(Shapes))]
        public void TransposeAndMultiply(int m, int k, int n)
        {
            // a: m x k, b: n x k; a * b^T is m x n
            float[] a = Values(m * k, 3), b = Values(n * k, 4);
            var expected = new float[m * n];
            for (var j = 0; j < n; j++) {
                for (var i = 0; i < m; i++) {
                    var sum = 0.0;
                    for (var p = 0; p < k; p++)
                        sum += (double)a[i + p * m] * b[j + p * n];
                    expected[i + j * m] = (float)sum;
                }
            }

            using var first = Matrix(m, k, a);
            using var second = Matrix(n, k, b);
            using var product = first.TransposeAndMultiply(second);
            product.RowCount.Should().Be((uint)m);
            product.ColumnCount.Should().Be((uint)n);
            AssertClose(expected, product.Segment.ToNewArray(), 1e-4f, 2e-3f);
        }

        [Avx512Theory, MemberData(nameof(Shapes))]
        public void TransposeThisAndMultiply(int m, int k, int n)
        {
            // a: k x m, b: k x n; a^T * b is m x n
            float[] a = Values(k * m, 5), b = Values(k * n, 6);
            var expected = new float[m * n];
            for (var j = 0; j < n; j++) {
                for (var i = 0; i < m; i++) {
                    var sum = 0.0;
                    for (var p = 0; p < k; p++)
                        sum += (double)a[p + i * k] * b[p + j * k];
                    expected[i + j * m] = (float)sum;
                }
            }

            using var first = Matrix(k, m, a);
            using var second = Matrix(k, n, b);
            using var product = first.TransposeThisAndMultiply(second);
            product.RowCount.Should().Be((uint)m);
            product.ColumnCount.Should().Be((uint)n);
            AssertClose(expected, product.Segment.ToNewArray(), 1e-4f, 2e-3f);
        }

        [Avx512Fact]
        public void ProductsRefuseSizesThatDoNotAgree()
        {
            using var a = _avx.CreateMatrix(3, 4, true);
            using var b = _avx.CreateMatrix(5, 6, true);
            FluentActions.Invoking(() => a.Multiply(b)).Should().Throw<ArgumentException>();
            FluentActions.Invoking(() => a.TransposeAndMultiply(b)).Should().Throw<ArgumentException>();
            FluentActions.Invoking(() => a.TransposeThisAndMultiply(b)).Should().Throw<ArgumentException>();
        }

        [Avx512Fact]
        public void MatrixTimesVector()
        {
            float[] a = Values(70 * 33, 7), v = Values(33, 8);
            using var cpuMatrix = _cpu.CreateMatrix(70, 33, _cpu.CreateSegment((float[])a.Clone()));
            using var cpuVector = _cpu.CreateVector(_cpu.CreateSegment((float[])v.Clone()));
            using var avxMatrix = Matrix(70, 33, a);
            using var avxVector = _avx.CreateVector(_avx.CreateSegment((float[])v.Clone()));
            using var expected = cpuMatrix.Multiply(cpuVector);
            using var actual = avxMatrix.Multiply(avxVector);
            AssertClose(expected.Segment.ToNewArray(), actual.Segment.ToNewArray(), 1e-4f, 1e-4f);
        }

        [Avx512Fact]
        public void ThreadsDoNotChangeAnyResult()
        {
            // large enough for every one of them to be split across threads
            float[] a = Values(700 * 600, 9), b = Values(600 * 90, 10), c = Values(90 * 600, 11), d = Values(700 * 90, 12), big = Values(1200003, 13);
            float[][] Run(int threads)
            {
                _avx.MaxDegreeOfParallelism = threads;
                using var first = Matrix(700, 600, a);
                using var second = Matrix(600, 90, b);
                using var third = Matrix(90, 600, c);
                using var fourth = Matrix(700, 90, d);
                using var product1 = first.Multiply(second);
                using var product2 = first.TransposeAndMultiply(third);
                using var product3 = first.TransposeThisAndMultiply(fourth);
                using var segment = _cpu.CreateSegment((float[])big.Clone());
                using var tanh = _avx.Tanh(segment);
                using var sum = _avx.Add(segment, tanh, 0.5f, 2f);
                return [product1.Segment.ToNewArray(), product2.Segment.ToNewArray(), product3.Segment.ToNewArray(), tanh.ToNewArray(), sum.ToNewArray()];
            }

            var one = Run(1);
            foreach (var threads in new[] { 2, 7, Environment.ProcessorCount }) {
                var many = Run(threads);
                for (var i = 0; i < one.Length; i++)
                    many[i].Should().Equal(one[i]);
            }
        }

        [Avx512Theory]
        [InlineData(1048577, 2)]    // 2 tasks: half is 524,288, already whole vectors, with one value over
        [InlineData(1048577, 0)]    // every core
        [InlineData(1048591, 2)]
        [InlineData(786433, 3)]     // the costly operations in 3 tasks: a third is 262,144, with one value over
        [InlineData(2097153, 3)]
        [InlineData(2097153, 4)]
        public void EveryValueIsReachedWhenSplitAcrossThreads(int size, int threads)
        {
            if (threads > 0)
                _avx.MaxDegreeOfParallelism = threads;

            // new results: the last values were left as the pooled memory had them
            CheckMap(size, (lap, x) => lap.Add(x, 1.5f));
            CheckMap(size, (lap, x) => lap.Sigmoid(x), -12f, 12f);
            CheckZip(size, (lap, x, y) => lap.Add(x, y));

            // in place: the last values were left unchanged
            CheckInPlace(size, (lap, x, y) => lap.AddInPlace(x, y));
            CheckInPlace(size, (lap, x, _) => lap.MultiplyInPlace(x, 1.25f));
        }

        [Avx512Theory]
        [InlineData(1048577, 2, 524304)]    // not 524,288: two of those leave the last value out
        [InlineData(1048577, 3, 349536)]
        [InlineData(1048576, 2, 524288)]
        [InlineData(17, 2, 16)]
        [InlineData(33, 32, 16)]
        public void TasksTogetherCoverEveryValue(int size, int tasks, int expected)
        {
            var chunk = (int)Kernels.ChunkSize(size, tasks);
            chunk.Should().Be(expected);
            (chunk % Kernels.Width).Should().Be(0);
            ((long)chunk * tasks).Should().BeGreaterThanOrEqualTo(size);
        }

        [Avx512Fact]
        public void ASegmentShorterThanTheShapeIsRefused()
        {
            // a matrix is made from a shape and a segment that nothing compares: half the values the shape needs
            using var tooShort = _avx.CreateMatrix(40, 30, _avx.CreateSegment(Values(600, 1)));
            using var right = Matrix(30, 3, Values(90, 2));
            using var left = Matrix(3, 40, Values(120, 3));
            using var sameRows = Matrix(40, 3, Values(120, 4));
            using var sameColumns = Matrix(3, 30, Values(90, 5));
            using var perColumn = _cpu.CreateSegment(Values(30, 6));
            using var perRow = _cpu.CreateSegment(Values(40, 7));

            // refused before any pointer runs past the end of the segment
            Assert.Throws<ArgumentException>(() => tooShort.Multiply(right));
            Assert.Throws<ArgumentException>(() => left.Multiply(tooShort));
            Assert.Throws<ArgumentException>(() => tooShort.TransposeAndMultiply(sameColumns));
            Assert.Throws<ArgumentException>(() => sameColumns.TransposeAndMultiply(tooShort));
            Assert.Throws<ArgumentException>(() => tooShort.TransposeThisAndMultiply(sameRows));
            Assert.Throws<ArgumentException>(() => sameRows.TransposeThisAndMultiply(tooShort));
            Assert.Throws<ArgumentException>(() => tooShort.AddToEachRow(perColumn));
            Assert.Throws<ArgumentException>(() => tooShort.AddToEachColumn(perRow));
            Assert.Throws<ArgumentException>(() => tooShort.MultiplyEachRowWith(perColumn));
            Assert.Throws<ArgumentException>(() => tooShort.MultiplyEachColumnWith(perRow));
            Assert.Throws<ArgumentException>(() => tooShort.ColumnSums());
            Assert.Throws<ArgumentException>(() => tooShort.RowSums());
            Assert.Throws<ArgumentException>(() => tooShort.Transpose());
        }

        [Avx512Fact]
        public void ATransposeStaysAnAvx512Matrix()
        {
            using var matrix = Matrix(9, 17, Values(9 * 17, 9));
            using var transposed = matrix.Transpose();
            transposed.Should().BeOfType<Avx512Matrix>();
            using var product = transposed.Multiply(matrix);
            product.Should().BeOfType<Avx512Matrix>();
        }

        [Fact]
        public void AnInfinityIsOnlyCloseToThatSameInfinity()
        {
            // the comparison of this class itself: neither a finite value nor the other infinity passes for an infinity
            float plus = float.PositiveInfinity, minus = float.NegativeInfinity;
            AssertClose([plus, minus], [plus, minus]);
            Assert.ThrowsAny<Xunit.Sdk.XunitException>(() => AssertClose([plus], [1f]));
            Assert.ThrowsAny<Xunit.Sdk.XunitException>(() => AssertClose([plus], [float.MaxValue]));
            Assert.ThrowsAny<Xunit.Sdk.XunitException>(() => AssertClose([plus], [minus]));
            Assert.ThrowsAny<Xunit.Sdk.XunitException>(() => AssertClose([minus], [plus]));
            Assert.ThrowsAny<Xunit.Sdk.XunitException>(() => AssertClose([1f], [plus]));
            Assert.ThrowsAny<Xunit.Sdk.XunitException>(() => AssertClose([plus], [float.NaN]));
            Assert.ThrowsAny<Xunit.Sdk.XunitException>(() => AssertClose([float.NaN], [minus]));
        }

        [Avx512Fact]
        public void AShapeWhoseSizeWrapsRoundIsRefused()
        {
            // 65,536 x 65,537 values are 65,536 more than 32 bits count: the matrix's size reads 65,536, and its segment has just that many
            const int Wrapped = 65536;
            using var tooLarge = _avx.CreateMatrix(Wrapped, Wrapped + 1, _avx.CreateSegment(Values(Wrapped, 1)));
            tooLarge.TotalSize.Should().Be(Wrapped);
            using var right = Matrix(Wrapped + 1, 1, Values(Wrapped + 1, 2));
            using var left = Matrix(1, Wrapped, Values(Wrapped, 3));
            using var sameRows = Matrix(Wrapped, 1, Values(Wrapped, 4));
            using var sameColumns = Matrix(1, Wrapped + 1, Values(Wrapped + 1, 5));
            using var perColumn = _cpu.CreateSegment(Values(Wrapped + 1, 6));
            using var perRow = _cpu.CreateSegment(Values(Wrapped, 7));

            // refused by the size its two counts give, before any pointer runs past the end of the segment
            Assert.Throws<ArgumentException>(() => tooLarge.Transpose());
            Assert.Throws<ArgumentException>(() => tooLarge.Multiply(right));
            Assert.Throws<ArgumentException>(() => left.Multiply(tooLarge));
            Assert.Throws<ArgumentException>(() => tooLarge.TransposeAndMultiply(sameColumns));
            Assert.Throws<ArgumentException>(() => sameColumns.TransposeAndMultiply(tooLarge));
            Assert.Throws<ArgumentException>(() => tooLarge.TransposeThisAndMultiply(sameRows));
            Assert.Throws<ArgumentException>(() => sameRows.TransposeThisAndMultiply(tooLarge));
            Assert.Throws<ArgumentException>(() => tooLarge.AddToEachRow(perColumn));
            Assert.Throws<ArgumentException>(() => tooLarge.AddToEachColumn(perRow));
            Assert.Throws<ArgumentException>(() => tooLarge.MultiplyEachRowWith(perColumn));
            Assert.Throws<ArgumentException>(() => tooLarge.MultiplyEachColumnWith(perRow));
            Assert.Throws<ArgumentException>(() => tooLarge.ColumnSums());
            Assert.Throws<ArgumentException>(() => tooLarge.RowSums());
        }

        [Avx512Fact]
        public void AResultWhoseSizeWrapsRoundIsRefused()
        {
            // 65,536 x 65,536 values count as zero in 32 bits: the result is not handed back as an empty matrix
            const int Side = 65536;
            using var column = Matrix(Side, 1, Values(Side, 1));
            using var row = Matrix(1, Side, Values(Side, 2));
            Assert.Throws<ArgumentException>(() => column.Multiply(row));
            Assert.Throws<ArgumentException>(() => column.TransposeAndMultiply(column));
            Assert.Throws<ArgumentException>(() => row.TransposeThisAndMultiply(row));
        }

        [Avx512Theory]
        [InlineData(2100, 600)]     // split across threads when more than one is allowed
        [InlineData(33, 16)]
        public void ValuesFromTheMatrixItselfAreReadAsTheyWere(int rows, int columns)
        {
            var values = Values(rows * columns, 31);
            var firstColumn = values[..rows];

            // the matrix's own first column as the values, against a copy of that column, on one thread and on many
            float[] Run(int threads, bool copied, Action<IMatrix<float>, IReadOnlyNumericSegment<float>> operation)
            {
                _avx.MaxDegreeOfParallelism = threads;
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
            foreach (var operation in operations) {
                var expected = Run(1, true, operation);
                foreach (var threads in new[] { 1, 2, 7, Environment.ProcessorCount }) {
                    Run(threads, true, operation).Should().Equal(expected);
                    Run(threads, false, operation).Should().Equal(expected);
                }
            }
        }

        [Avx512Fact]
        public void ReadOnlyTensorsAreMadeIntoThisProvidersTypes()
        {
            // the public entry point ReadOnlyX.Create(lap): the copy goes through the provider's own factory, so a product of it
            // keeps to the provider's thread limit
            float[] a = Values(2100 * 600, 21), b = Values(600 * 90, 22);
            using var readOnlyFirst = new ReadOnlyMatrix<float>(a, 2100, 600).Create(_avx);
            using var readOnlySecond = new ReadOnlyMatrix<float>(b, 600, 90).Create(_avx);
            readOnlyFirst.Should().BeOfType<Avx512Matrix>();
            readOnlySecond.Should().BeOfType<Avx512Matrix>();
            new ReadOnlyVector<float>(Values(100, 23)).Create(_avx).Should().BeOfType<Avx512Vector>();
            new ReadOnlyTensor3D<float>(Values(2 * 3 * 4, 24), 2, 3, 4).Create(_avx).Should().BeOfType<Avx512Tensor3D>();
            new ReadOnlyTensor4D<float>(Values(5 * 2 * 3 * 4, 25), 5, 2, 3, 4).Create(_avx).Should().BeOfType<Avx512Tensor4D>();

            _avx.MaxDegreeOfParallelism = 1;
            var before = Kernels.ParallelRuns;
            using var product = readOnlyFirst.Multiply(readOnlySecond);
            Kernels.ParallelRuns.Should().Be(before);
            using var first = Matrix(2100, 600, a);
            using var second = Matrix(600, 90, b);
            using var expected = first.Multiply(second);
            product.Segment.ToNewArray().Should().Equal(expected.Segment.ToNewArray());

            // what was read is copied: the read-only values stay as they were
            readOnlyFirst.Segment[0] = 1234f;
            a[0].Should().NotBe(1234f);
        }

        [Fact]
        public void EveryProviderMakesReadOnlyTensorsIntoItsOwnTypes()
        {
            new ReadOnlyMatrix<float>(Values(12, 26), 3, 4).Create(_mkl).Should().BeOfType<BrightData.MKL.MklMatrix>();
            new ReadOnlyVector<float>(Values(12, 27)).Create(_mkl).Should().BeOfType<BrightData.MKL.MklVector>();
            // (MKL's 3D and 4D types are internal: compared with what the provider makes itself)
            new ReadOnlyTensor3D<float>(Values(24, 28), 2, 3, 4).Create(_mkl).Should().BeOfType(_mkl.CreateTensor3D(2, 3, 4, true).GetType());
            new ReadOnlyTensor4D<float>(Values(48, 29), 2, 2, 3, 4).Create(_mkl).Should().BeOfType(_mkl.CreateTensor4D(2, 2, 3, 4, true).GetType());
        }

        [Avx512Fact]
        public void ALimitOfOneThreadKeepsTheWorkOnTheCallingThread()
        {
            // each of these is large enough to be split across threads
            float[] a = Values(2100 * 600, 9), b = Values(600 * 90, 10), c = Values(90 * 600, 11), d = Values(2100 * 90, 12), big = Values(1200003, 13);
            float[] perColumn = Values(600, 14), perRow = Values(2100, 15);
            float[][] Run(int threads)
            {
                _avx.MaxDegreeOfParallelism = threads;
                using var first = Matrix(2100, 600, a);
                using var second = Matrix(600, 90, b);
                using var third = Matrix(90, 600, c);
                using var fourth = Matrix(2100, 90, d);
                using var transposed = first.Transpose();
                using var product1 = first.Multiply(second);
                using var product2 = first.TransposeAndMultiply(third);
                using var product3 = first.TransposeThisAndMultiply(fourth);
                using var segment = _cpu.CreateSegment((float[])big.Clone());
                using var tanh = _avx.Tanh(segment);
                using var columnValues = _cpu.CreateSegment(perColumn);
                using var rowValues = _cpu.CreateSegment(perRow);
                using var changed = Matrix(2100, 600, a);
                changed.AddToEachRow(columnValues);
                changed.MultiplyEachColumnWith(rowValues);
                return [transposed.Segment.ToNewArray(), product1.Segment.ToNewArray(), product2.Segment.ToNewArray(), product3.Segment.ToNewArray(), tanh.ToNewArray(), changed.Segment.ToNewArray()];
            }

            // one thread allowed: nothing is handed to another thread
            var before = Kernels.ParallelRuns;
            var one = Run(1);
            Kernels.ParallelRuns.Should().Be(before);

            // the transpose is the default provider's, value for value
            using var cpuMatrix = _cpu.CreateMatrix(2100, 600, _cpu.CreateSegment((float[])a.Clone()));
            using var cpuTransposed = cpuMatrix.Transpose();
            one[0].Should().Equal(cpuTransposed.Segment.ToNewArray());
            Kernels.ParallelRuns.Should().Be(before);

            // more allowed: the same work is split - the transpose too - and gives the same values
            _avx.MaxDegreeOfParallelism = 4;
            using (var matrix = Matrix(2100, 600, a)) {
                using var transposed = matrix.Transpose();
                Kernels.ParallelRuns.Should().Be(before + 1);
                transposed.Segment.ToNewArray().Should().Equal(one[0]);
            }
            var many = Run(4);
            Kernels.ParallelRuns.Should().BeGreaterThan(before + 1);
            for (var i = 0; i < one.Length; i++)
                many[i].Should().Equal(one[i]);
        }

        [Avx512Theory]
        [InlineData(1, 1)]
        [InlineData(1, 40)]
        [InlineData(40, 1)]
        [InlineData(33, 65)]
        [InlineData(100, 31)]
        [InlineData(2100, 600)]     // split across threads when more than one is allowed
        public void TransposeIsTheDefaultProvidersTranspose(int rows, int columns)
        {
            var values = Values(rows * columns, rows + columns);
            using var cpuMatrix = _cpu.CreateMatrix((uint)rows, (uint)columns, _cpu.CreateSegment((float[])values.Clone()));
            using var expected = cpuMatrix.Transpose();
            foreach (var threads in new[] { 1, 3, Environment.ProcessorCount }) {
                _avx.MaxDegreeOfParallelism = threads;
                using var matrix = Matrix(rows, columns, values);
                using var actual = matrix.Transpose();
                actual.RowCount.Should().Be((uint)columns);
                actual.ColumnCount.Should().Be((uint)rows);
                actual.Segment.ToNewArray().Should().Equal(expected.Segment.ToNewArray());
            }
        }

        [Avx512Theory]
        [InlineData(1, 1)]
        [InlineData(5, 3)]
        [InlineData(17, 33)]
        [InlineData(33, 16)]
        [InlineData(1000, 400)]
        [InlineData(2100, 600)]
        public void RowAndColumnOperations(int rows, int columns)
        {
            var values = Values(rows * columns, rows);
            float[] perColumn = Values(columns, 20), perRow = Values(rows, 21);
            using var columnValues = _cpu.CreateSegment(perColumn);
            using var rowValues = _cpu.CreateSegment(perRow);

            void Check(Action<IMatrix<float>> operation)
            {
                using var expected = _cpu.CreateMatrix((uint)rows, (uint)columns, _cpu.CreateSegment((float[])values.Clone()));
                using var actual = Matrix(rows, columns, values);
                operation(expected);
                operation(actual);
                AssertClose(expected.Segment.ToNewArray(), actual.Segment.ToNewArray());
            }
            Check(matrix => matrix.AddToEachRow(columnValues));
            Check(matrix => matrix.AddToEachColumn(rowValues));
            Check(matrix => matrix.MultiplyEachRowWith(columnValues));
            Check(matrix => matrix.MultiplyEachColumnWith(rowValues));

            using var cpuMatrix = _cpu.CreateMatrix((uint)rows, (uint)columns, _cpu.CreateSegment((float[])values.Clone()));
            using var avxMatrix = Matrix(rows, columns, values);
            using (var expected = cpuMatrix.ColumnSums())
            using (var actual = avxMatrix.ColumnSums())
                AssertClose(expected.Segment.ToNewArray(), actual.Segment.ToNewArray(), 2e-4f, 2e-6f * rows);
            using (var expected = cpuMatrix.RowSums())
            using (var actual = avxMatrix.RowSums())
                AssertClose(expected.Segment.ToNewArray(), actual.Segment.ToNewArray(), 2e-4f, 2e-6f * columns);
        }
    }
}
