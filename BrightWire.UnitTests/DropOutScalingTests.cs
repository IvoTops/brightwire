using System;
using System.IO;
using System.Linq;
using BrightData;
using BrightData.UnitTests.Helper;
using BrightWire.ExecutionGraph;
using BrightWire.UnitTests.Helper;
using AwesomeAssertions;
using Xunit;

namespace BrightWire.UnitTests
{
    /// <summary>
    /// Drop out scales the values it keeps by 1 / (share kept), so the signal's expected size does not change
    /// </summary>
    public class DropOutScalingTests : CpuBase
    {
        readonly GraphFactory _factory;

        public DropOutScalingTests()
        {
            _factory = new GraphFactory(_cpu);
        }

        [Theory]
        [InlineData(0.25f)]
        [InlineData(0.4f)]
        [InlineData(0.8f)]
        public void KeptValuesAreScaledByTheShareKept(float drop)
        {
            const uint size = 100;
            var node = _factory.CreateDropOut(drop);
            var context = new TestingContext(_cpu);
            var input = _cpu.CreateMatrix(size, size, (_, _) => 1f);
            node.Forward(input.AsGraphData(), context);

            var output = context.Forward.First();
            var values = output.Item1.Data.GetMatrix().Segment.ToNewArray();

            // ones come out as 0 or 1 / (1 - drop)
            var kept = 1f / (1f - drop);
            values.Should().OnlyContain(v => v == 0f || Math.Abs(v - kept) < 1e-5f);

            // the share dropped is the one asked for, and the mean stays 1 (10,000 values)
            values.Count(v => v == 0f).Should().BeCloseTo((int)(drop * size * size), 300);
            values.Average().Should().BeApproximately(1f, 0.08f);

            // the error signal passes back through the same filter
            var backward = output.Item2.Backward(input.Clone().AsGraphData(), context, [node]).ToList();
            backward.First().Signal.GetMatrix().Segment.ToNewArray().Should().Equal(values);
        }

        [Fact]
        public void FullDropOutGivesZeroesAndNeverAsksTheSampler()
        {
            const uint size = 100;

            // two contexts from the same seed, set up alike: only the first runs a forward and a backward pass
            using var first = new BrightDataContext(null, 0);
            using var second = new BrightDataContext(null, 0);
            var node = new GraphFactory(first.LinearAlgebraProvider).CreateDropOut(1f);
            new GraphFactory(second.LinearAlgebraProvider).CreateDropOut(1f);

            var lap = first.LinearAlgebraProvider;
            var context = new TestingContext(lap);
            var input = lap.CreateMatrix(size, size, (i, j) => 1f + i + j);
            node.Forward(input.AsGraphData(), context);

            // every value is dropped: zero, not 1 / (1 - 1)
            var output = context.Forward.First();
            output.Item1.Data.GetMatrix().Segment.ToNewArray().Should().OnlyContain(v => v == 0f);

            // and so is the error signal on its way back
            var backward = output.Item2.Backward(input.Clone().AsGraphData(), context, [node]).ToList();
            backward.First().Signal.GetMatrix().Segment.ToNewArray().Should().OnlyContain(v => v == 0f);

            // no random number was drawn: the sampler, which keeps a value once in a great while even at 1, was never asked
            first.NextRandomFloat().Should().Be(second.NextRandomFloat());
        }

        [Fact]
        public void ARateThatIsReadReplacesTheSampler()
        {
            const uint size = 100;
            var node = _factory.CreateDropOut(0.25f);

            // the node reads the state of one made with another rate
            using var stream = new MemoryStream();
            using (var writer = new BinaryWriter(stream, System.Text.Encoding.UTF8, true))
                _factory.CreateDropOut(0.75f).WriteTo(writer);
            stream.Position = 0;
            using (var reader = new BinaryReader(stream))
                node.ReadFrom(_factory, reader);

            var context = new TestingContext(_cpu);
            var input = _cpu.CreateMatrix(size, size, (_, _) => 1f);
            node.Forward(input.AsGraphData(), context);
            var values = context.Forward.First().Item1.Data.GetMatrix().Segment.ToNewArray();

            // dropped at the rate read (three in four, of 10,000 values), kept values scaled for it (x 4), and the mean still 1
            values.Should().OnlyContain(v => v == 0f || Math.Abs(v - 4f) < 1e-5f);
            values.Count(v => v == 0f).Should().BeCloseTo(7500, 300);
            values.Average().Should().BeApproximately(1f, 0.08f);
        }
    }
}
