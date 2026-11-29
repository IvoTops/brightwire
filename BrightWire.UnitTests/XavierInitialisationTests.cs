using System;
using System.Linq;
using BrightData.UnitTests.Helper;
using BrightWire.ExecutionGraph;
using AwesomeAssertions;
using Xunit;

namespace BrightWire.UnitTests
{
    /// <summary>
    /// Xavier (Glorot) initialisation: uniform between -limit and +limit, limit = sqrt(parameter / (inputs + outputs))
    /// </summary>
    public class XavierInitialisationTests : CpuBase
    {
        const uint Inputs = 300, Outputs = 276;
        readonly GraphFactory _factory;

        public XavierInitialisationTests()
        {
            _factory = new GraphFactory(_cpu);
        }

        static (float Min, float Max, double Mean, double StdDev) Summarise(float[] values)
        {
            var mean = values.Average(v => (double)v);
            var variance = values.Average(v => (v - mean) * (v - mean));
            return (values.Min(), values.Max(), mean, Math.Sqrt(variance));
        }

        [Fact]
        public void WeightsFillTheGlorotRangeOnBothSidesOfZero()
        {
            using var weight = _factory.WeightInitialisation.Xavier.CreateWeight(Inputs, Outputs);
            var (min, max, mean, stdDev) = Summarise(weight.Segment.ToNewArray());

            // sqrt(6 / 576) = 0.102: the 82,800 weights reach close to both ends and never pass them
            var limit = MathF.Sqrt(6f / (Inputs + Outputs));
            min.Should().BeInRange(-limit, -0.95f * limit);
            max.Should().BeInRange(0.95f * limit, limit);

            // a variance of 2 / (inputs + outputs) around zero
            mean.Should().BeApproximately(0, 0.002);
            stdDev.Should().BeApproximately(Math.Sqrt(2.0 / (Inputs + Outputs)), 0.002);
        }

        [Fact]
        public void ParameterSetsTheRange()
        {
            using var weight = _factory.XavierWeightInitialisation(24f).CreateWeight(Inputs, Outputs);
            var (min, max, mean, _) = Summarise(weight.Segment.ToNewArray());

            // four times the parameter, twice the range
            var limit = MathF.Sqrt(24f / (Inputs + Outputs));
            min.Should().BeInRange(-limit, -0.95f * limit);
            max.Should().BeInRange(0.95f * limit, limit);
            mean.Should().BeApproximately(0, 0.004);
        }
    }
}
