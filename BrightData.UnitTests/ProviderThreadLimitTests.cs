using System;
using System.Linq;
using BrightData.UnitTests.Helper;
using AwesomeAssertions;
using Xunit;

namespace BrightData.UnitTests
{
    /// <summary>
    /// The default provider's parallel operations are held to LinearAlgebraProvider.MaxDegreeOfParallelism, and give the same values
    /// on one thread as on many
    /// </summary>
    public class ProviderThreadLimitTests : CpuBase
    {
        float[] Run(int threads, Func<IMatrix<float>> operation)
        {
            _cpu.MaxDegreeOfParallelism = threads;
            using var result = operation();
            return result.Segment.ToNewArray();
        }

        IMatrix<float> Random(uint rows, uint columns, int seed)
        {
            var random = new Random(seed);
            return _cpu.CreateMatrix(rows, columns, (_, _) => random.NextSingle() * 2f - 1f);
        }

        [Fact]
        public void TheLimitStartsAtTheProcessorCountAndIsOneAtLeast()
        {
            _cpu.MaxDegreeOfParallelism.Should().Be(Environment.ProcessorCount);
            _cpu.MaxDegreeOfParallelism = 0;
            _cpu.MaxDegreeOfParallelism.Should().Be(1);
        }

        [Theory]
        [InlineData(300u, 500u, 300u)]   // a batch of rows: the blockwise route (MatrixMultiplyFloatFromColumns)
        [InlineData(100u, 200u, 3000u)]  // a wide result: the whole left matrix transposed first (MatrixMultiplyFloat)
        [InlineData(1024u, 1u, 512u)]    // a column times a row (OuterProductFloat)
        public void AProductIsTheSameOnOneThreadAsOnMany(uint rows, uint shared, uint columns)
        {
            using var left = Random(rows, shared, 1);
            using var right = Random(shared, columns, 2);
            var one = Run(1, () => left.Multiply(right));
            var many = Run(8, () => left.Multiply(right));
            one.Should().Equal(many);
            one.Any(v => v != 0f).Should().BeTrue();
        }

        [Fact]
        public void ATransposeIsTheSameOnOneThreadAsOnMany()
        {
            // 1024 x 1024 values: over the size from which a transpose is spread over threads
            using var matrix = Random(1024, 1024, 3);
            var one = Run(1, () => matrix.Transpose());
            var many = Run(8, () => matrix.Transpose());
            one.Should().Equal(many);
            // stored a column after another: value 1 is the transpose's (1, 0) = the matrix's (0, 1)
            one[1].Should().Be(matrix[0u, 1u]);
        }

        [Theory]
        [InlineData(1)]
        [InlineData(2)]
        [InlineData(3)]
        public void TheSpanHelpersKeepToTheProcessWideLimit(int threads)
        {
            // 100,000 values: over the size from which a span helper is spread over threads
            var values = Enumerable.Range(0, 100_000).Select(i => (float)i).ToArray();
            var before = BrightData.Helper.SpanParallel.MaxDegreeOfParallelism;
            try {
                BrightData.Helper.SpanParallel.MaxDegreeOfParallelism = threads;
                for (var pass = 0; pass < 5; pass++) {
                    var seen = new System.Collections.Concurrent.ConcurrentDictionary<int, bool>();
                    var visited = new int[values.Length];
                    ExtensionMethods.Analyse<float>(values, (_, i) => {
                        seen.TryAdd(Environment.CurrentManagedThreadId, true);
                        System.Threading.Interlocked.Increment(ref visited[i]);
                    });
                    visited.Should().OnlyContain(v => v == 1);
                    seen.Count.Should().BeLessThanOrEqualTo(threads);
                    if (threads == 1)
                        seen.Keys.Should().Equal(Environment.CurrentManagedThreadId);
                }
                // and the same values on any number of threads
                using var mapped = ((ReadOnlySpan<float>)values).MapParallel(v => v * 2f + 1f);
                mapped.Span.ToArray().Should().Equal(values.Select(v => v * 2f + 1f));
            }
            finally {
                BrightData.Helper.SpanParallel.MaxDegreeOfParallelism = before;
            }
        }

        [Fact]
        public void ASegmentIsSetToOneValue()
        {
            using var matrix = Random(200, 100, 4);
            matrix.Segment.Set(2.5f);
            matrix.Segment.ToNewArray().Should().OnlyContain(v => v == 2.5f);
        }
    }
}
