using System;
using System.Linq;
using BrightData;
using BrightData.UnitTests.Helper;
using BrightWire.ExecutionGraph;
using AwesomeAssertions;
using Xunit;

namespace BrightWire.UnitTests
{
    /// <summary>
    /// Gaussian initialisation: the standard deviation asked for, calibrated by the connection count as the setting says
    /// </summary>
    public class GaussianInitialisationTests : CpuBase
    {
        const uint Inputs = 300, Outputs = 276;
        const float StdDev = 0.1f;
        readonly GraphFactory _factory;

        public GaussianInitialisationTests()
        {
            _factory = new GraphFactory(_cpu);
        }

        // 82,800 weights: their standard deviation is within 3% of the expected one, their mean within 3% of it from zero
        static void Check(IMatrix<float> weight, double expectedStdDev)
        {
            var values = weight.Segment.ToNewArray();
            var mean = values.Average(v => (double)v);
            var stdDev = Math.Sqrt(values.Average(v => (v - mean) * (v - mean)));
            stdDev.Should().BeApproximately(expectedStdDev, expectedStdDev * 0.03);
            mean.Should().BeApproximately(0, expectedStdDev * 0.03);
        }

        [Theory]
        [InlineData(GaussianVarianceCount.FanIn, 300)]
        [InlineData(GaussianVarianceCount.FanOut, 276)]
        [InlineData(GaussianVarianceCount.FanInFanOut, 576)]
        public void SquareRootNDividesByTheSquareRootOfTheConnections(GaussianVarianceCount count, int connections)
        {
            using var weight = _factory.GaussianWeightInitialisation(true, StdDev, GaussianVarianceCalibration.SquareRootN, count).CreateWeight(Inputs, Outputs);

            // 0.1 / sqrt(300) = 0.0058 for the incoming connections; multiplied it would be 1.73
            Check(weight, StdDev / Math.Sqrt(connections));
        }

        [Fact]
        public void TheDefaultDividesByTheSquareRootOfTheIncomingConnections()
        {
            using var weight = _factory.WeightInitialisation.Gaussian.CreateWeight(Inputs, Outputs);
            Check(weight, StdDev / Math.Sqrt(Inputs));
        }

        [Fact]
        public void SquareRoot2NMultipliesByTheSquareRootOfTwoOverTheConnections()
        {
            using var weight = _factory.GaussianWeightInitialisation(true, StdDev, GaussianVarianceCalibration.SquareRoot2N).CreateWeight(Inputs, Outputs);
            Check(weight, StdDev * Math.Sqrt(2.0 / Inputs));
        }

        [Fact]
        public void WithoutAConnectionCountTheStandardDeviationIsTheOneAskedFor()
        {
            using var weight = _factory.GaussianWeightInitialisation(true, StdDev, GaussianVarianceCalibration.SquareRootN, GaussianVarianceCount.None).CreateWeight(Inputs, Outputs);
            Check(weight, StdDev);
        }
    }
}
