using System;
using System.Linq;
using BrightData.UnitTests.Helper;
using BrightWire.ExecutionGraph;
using BrightWire.ExecutionGraph.Node;
using AwesomeAssertions;
using Xunit;

namespace BrightWire.UnitTests
{
    /// <summary>
    /// A checkpoint read into an existing feed forward layer (LoadParameters) whose weight or bias has other shapes is refused, and
    /// the layer stays as it was; one that fits is taken
    /// </summary>
    public class FeedForwardLoadTests : CpuBase
    {
        readonly GraphFactory _factory;

        public FeedForwardLoadTests()
        {
            _factory = new GraphFactory(_cpu);
        }

        static void Fill(NodeBase node, int seed)
        {
            var random = new Random(seed);
            var layer = (IFeedForward)node;
            foreach (var segment in new[] { layer.Weight.Segment, layer.Bias.Segment }) {
                for (uint i = 0; i < segment.Size; i++)
                    segment[i] = random.NextSingle() - 0.5f;
            }
        }

        static float[] Parameters(NodeBase node)
        {
            var layer = (IFeedForward)node;
            return [.. layer.Weight.Segment.ToNewArray(), .. layer.Bias.Segment.ToNewArray()];
        }

        NodeBase Layer(bool dropConnect, uint inputSize, uint outputSize, float dropOut, int seed)
        {
            var ret = dropConnect ? _factory.CreateDropConnect(dropOut, inputSize, outputSize, "layer") : _factory.CreateFeedForward(inputSize, outputSize, "layer");
            Fill(ret, seed);
            return ret;
        }

        [Theory]
        [InlineData(false, 4u, 3u, 2u, 3u)]
        [InlineData(false, 2u, 3u, 4u, 3u)]
        [InlineData(false, 3u, 4u, 3u, 2u)]
        [InlineData(false, 3u, 2u, 3u, 4u)]
        [InlineData(true, 4u, 3u, 2u, 3u)]
        [InlineData(true, 3u, 2u, 3u, 4u)]
        public void ACheckpointOfOtherShapesIsRefusedAndChangesNothing(bool dropConnect, uint inputSize, uint outputSize, uint savedInputSize, uint savedOutputSize)
        {
            var layer = Layer(dropConnect, inputSize, outputSize, 0.2f, 1);
            var before = layer.SerialiseTo(null, null, null).Data;
            var parametersBefore = Parameters(layer);
            var (weight, bias) = (((IFeedForward)layer).Weight, ((IFeedForward)layer).Bias);

            var saved = Layer(dropConnect, savedInputSize, savedOutputSize, 0.6f, 2);
            var load = () => layer.LoadParameters(_factory, saved.SerialiseTo(null, null, null));
            load.Should().Throw<ArgumentException>();

            var feedForward = (IFeedForward)layer;
            feedForward.InputSize.Should().Be(inputSize);
            feedForward.OutputSize.Should().Be(outputSize);
            feedForward.Weight.Should().BeSameAs(weight);
            feedForward.Bias.Should().BeSameAs(bias);
            Parameters(layer).Should().Equal(parametersBefore);
            layer.SerialiseTo(null, null, null).Data.Should().Equal(before, "a refused checkpoint leaves the layer as it was (a drop connect layer's rate too)");

            // and it still takes a checkpoint that fits
            var fits = Layer(dropConnect, inputSize, outputSize, 0.6f, 3);
            layer.LoadParameters(_factory, fits.SerialiseTo(null, null, null));
            Parameters(layer).Should().Equal(Parameters(fits));
            layer.SerialiseTo(null, null, null).Data.Should().Equal(fits.SerialiseTo(null, null, null).Data);
            feedForward.Weight.Should().BeSameAs(weight, "the layer keeps its own matrices");
        }
    }
}
