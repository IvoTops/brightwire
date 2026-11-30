using System.Linq;
using BrightData.LinearAlgebra.Segments;
using BrightData.UnitTests.Helper;
using AwesomeAssertions;
using Xunit;

namespace BrightData.UnitTests
{
    /// <summary>
    /// MKL's PointwiseDivideInPlace writes the quotient over the target where both segments are one run of an array, and goes
    /// through a new segment otherwise: the values are the default provider's (to a part in a million) either way
    /// </summary>
    public class MklInPlaceDivideTests : CpuBase
    {
        // MKL's division may differ from the default provider's in the last bit
        static void ShouldBeClose(float[] actual, float[] expected)
        {
            actual.Should().HaveCount(expected.Length);
            for (var i = 0; i < expected.Length; i++)
                actual[i].Should().BeApproximately(expected[i], 1e-6f * System.Math.Max(1f, System.Math.Abs(expected[i])), $"value {i}");
        }

        static float[] Values(int size, int seed, float low)
        {
            var random = new System.Random(seed);
            var ret = new float[size];
            for (var i = 0; i < size; i++)
                ret[i] = low + 2f * random.NextSingle();
            return ret;
        }

        [Fact]
        public void TheQuotientIsWrittenOverTheTarget()
        {
            const int size = 1000;
            var a = Values(size, 1, -1f);
            var b = Values(size, 2, 0.5f);

            using var cpuTarget = _cpu.CreateSegment((float[])a.Clone());
            using var cpuOther = _cpu.CreateSegment((float[])b.Clone());
            _cpu.PointwiseDivideInPlace(cpuTarget, cpuOther);

            using var mklTarget = _mkl.CreateSegment((float[])a.Clone());
            using var mklOther = _mkl.CreateSegment((float[])b.Clone());
            var (array, _, _) = mklTarget.GetUnderlyingArray();
            _mkl.PointwiseDivideInPlace(mklTarget, mklOther);
            mklTarget.GetUnderlyingArray().Array.Should().BeSameAs(array, "the target keeps its own memory");
            ShouldBeClose(mklTarget.ToNewArray(), cpuTarget.ToNewArray());
            mklOther.ToNewArray().Should().Equal(b, "the divisor is only read");
        }

        [Fact]
        public void ASegmentDividedByItselfIsOnes()
        {
            using var segment = _mkl.CreateSegment(Values(100, 3, 0.5f));
            _mkl.PointwiseDivideInPlace(segment, segment);
            ShouldBeClose(segment.ToNewArray(), new float[100].Select(_ => 1f).ToArray());
        }

        [Fact]
        public void PartsOfArraysAndStridedSegmentsGiveTheSameValues()
        {
            // two columns of one matrix: one array, ranges apart
            var values = Values(40, 4, 0.5f);
            using var cpuMatrix = _cpu.CreateMatrix(10, 4, (i, j) => values[j * 10 + i]);
            using var mklMatrix = _mkl.CreateMatrix(10, 4, (i, j) => values[j * 10 + i]);
            _cpu.PointwiseDivideInPlace(cpuMatrix.GetColumn(1), cpuMatrix.GetColumn(3));
            _mkl.PointwiseDivideInPlace(mklMatrix.GetColumn(1), mklMatrix.GetColumn(3));
            ShouldBeClose(mklMatrix.Segment.ToNewArray(), cpuMatrix.Segment.ToNewArray());

            // rows of a column major matrix: a stride other than 1 goes the old way
            _cpu.PointwiseDivideInPlace(cpuMatrix.GetRow(2), cpuMatrix.GetRow(7));
            _mkl.PointwiseDivideInPlace(mklMatrix.GetRow(2), mklMatrix.GetRow(7));
            ShouldBeClose(mklMatrix.Segment.ToNewArray(), cpuMatrix.Segment.ToNewArray());

            // a target that partly overlaps the divisor goes the old way too: every quotient is of the values as they were
            var original = Values(30, 5, 0.5f);
            using var mklSegment = _mkl.CreateSegment((float[])original.Clone());
            _mkl.PointwiseDivideInPlace(new MutableTensorSegmentWrapper<float>(mklSegment, 0, 1, 20), new MutableTensorSegmentWrapper<float>(mklSegment, 5, 1, 20));
            var expected = (float[])original.Clone();
            for (var i = 0; i < 20; i++)
                expected[i] = original[i] / original[i + 5];
            ShouldBeClose(mklSegment.ToNewArray(), expected);
        }
    }
}
