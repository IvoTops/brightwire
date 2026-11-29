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
    /// Drop connect scales the connections it keeps by 1 / (share kept), so the layer's expected output does not change
    /// </summary>
    public class DropConnectScalingTests : CpuBase
    {
        const uint Size = 100;
        readonly GraphFactory _factory;

        public DropConnectScalingTests()
        {
            _factory = CreateFactory(_cpu);
        }

        // every weight 1 and no bias: fed the identity matrix, the layer's output is the filter it laid over its weights
        static GraphFactory CreateFactory(BrightData.LinearAlgebra.LinearAlgebraProvider<float> lap)
        {
            var ret = new GraphFactory(lap);
            ret.CurrentPropertySet.Use(ret.ConstantWeightInitialisation(0f, 1f));
            return ret;
        }

        static IMatrix<float> CreateIdentity(BrightData.LinearAlgebra.LinearAlgebraProvider<float> lap) => lap.CreateMatrix(Size, Size, (i, j) => i == j ? 1f : 0f);

        [Theory]
        [InlineData(0.25f)]
        [InlineData(0.4f)]
        [InlineData(0.8f)]
        public void KeptConnectionsAreScaledByTheShareKept(float drop)
        {
            var node = _factory.CreateDropConnect(drop, Size, Size);
            var context = new TestingContext(_cpu);
            node.Forward(CreateIdentity(_cpu).AsGraphData(), context);

            var output = context.Forward.First();
            var filter = output.Item1.Data.GetMatrix().Segment.ToNewArray();

            // a connection is 0 or 1 / (1 - drop)
            var kept = 1f / (1f - drop);
            filter.Should().OnlyContain(v => v == 0f || Math.Abs(v - kept) < 1e-5f);

            // the share dropped is the one asked for, and the mean stays 1 (10,000 connections)
            filter.Count(v => v == 0f).Should().BeCloseTo((int)(drop * Size * Size), 300);
            filter.Average().Should().BeApproximately(1f, 0.08f);

            // an error of ones comes back through the same connections: for each input the sum of what it kept (values are stored a column
            // after another)
            using var error = _cpu.CreateMatrix(Size, Size, (_, _) => 1f);
            var backward = output.Item2.Backward(error.AsGraphData(), context, [node]).ToList();
            var signal = backward.First().Signal.GetMatrix();
            for (uint input = 0; input < Size; input++) {
                var expected = 0f;
                for (uint j = 0; j < Size; j++)
                    expected += filter[j * Size + input];
                signal[0, input].Should().BeApproximately(expected, 1e-2f);
            }
        }

        [Fact]
        public void FullDropConnectGivesZeroesAndNeverAsksTheSampler()
        {
            // two contexts from the same seed, set up alike: only the first runs a forward and a backward pass
            using var first = new BrightDataContext(null, 0);
            using var second = new BrightDataContext(null, 0);
            var lap = first.LinearAlgebraProvider;
            var node = CreateFactory(lap).CreateDropConnect(1f, Size, Size);
            CreateFactory(second.LinearAlgebraProvider).CreateDropConnect(1f, Size, Size);

            var context = new TestingContext(lap);
            node.Forward(CreateIdentity(lap).AsGraphData(), context);

            // every connection is dropped: zero, not 1 / (1 - 1)
            var output = context.Forward.First();
            output.Item1.Data.GetMatrix().Segment.ToNewArray().Should().OnlyContain(v => v == 0f);

            // and nothing comes back through them
            using var error = lap.CreateMatrix(Size, Size, (i, j) => 1f + i + j);
            var backward = output.Item2.Backward(error.AsGraphData(), context, [node]).ToList();
            backward.First().Signal.GetMatrix().Segment.ToNewArray().Should().OnlyContain(v => v == 0f);

            // no random number was drawn: the sampler, which keeps a connection once in a great while even at 1, was never asked
            first.NextRandomFloat().Should().Be(second.NextRandomFloat());
        }

        [Fact]
        public void ARateThatIsReadReplacesTheSampler()
        {
            var node = _factory.CreateDropConnect(0.25f, Size, Size);

            // the node reads the state of one made with another rate
            using var stream = new MemoryStream();
            using (var writer = new BinaryWriter(stream, System.Text.Encoding.UTF8, true))
                _factory.CreateDropConnect(0.75f, Size, Size).WriteTo(writer);
            stream.Position = 0;
            using (var reader = new BinaryReader(stream))
                node.ReadFrom(_factory, reader);

            var context = new TestingContext(_cpu);
            node.Forward(CreateIdentity(_cpu).AsGraphData(), context);
            var filter = context.Forward.First().Item1.Data.GetMatrix().Segment.ToNewArray();

            // dropped at the rate read (three in four, of 10,000 connections), kept connections scaled for it (x 4), and the mean still 1
            filter.Should().OnlyContain(v => v == 0f || Math.Abs(v - 4f) < 1e-5f);
            filter.Count(v => v == 0f).Should().BeCloseTo(7500, 300);
            filter.Average().Should().BeApproximately(1f, 0.08f);
        }
    }
}
