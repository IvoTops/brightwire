using System.Collections.Generic;
using System.IO;
using BrightData;
using BrightData.UnitTests.Helper;
using BrightWire.ExecutionGraph;
using BrightWire.UnitTests.Helper;
using AwesomeAssertions;
using Xunit;

namespace BrightWire.UnitTests
{
    /// <summary>
    /// The feed forward layer's bias is updated through the optimiser the layer was created with, as its weights are
    /// </summary>
    public class FeedForwardBiasTests : CpuBase
    {
        readonly GraphFactory _factory;

        public FeedForwardBiasTests()
        {
            _factory = new GraphFactory(_cpu);
        }

        // four rows whose mean error is 0.5 for the first output and -20 for the second
        IMatrix<float> CreateError() => _cpu.CreateMatrix(4, 2, (_, j) => j == 0 ? 0.5f : -20f);

        [Fact]
        public void BiasFollowsPlainGradientDescentWithoutAnOptimiser()
        {
            // a graph factory's own default is RMSProp: take it away
            _factory.CurrentPropertySet.TemplateGradientDescentDescriptor = null;
            var layer = (IFeedForward)_factory.CreateFeedForward(3, 2);
            using var error = CreateError();
            layer.UpdateBias(error, new MockLearningContext { LearningRate = 0.1f, CurrentEpoch = 1 });

            // learning rate x the batch's mean error
            var bias = layer.Bias.Segment.ToNewArray();
            bias[0].Should().BeApproximately(0.05f, 1e-6f);
            bias[1].Should().BeApproximately(-2f, 1e-5f);
        }

        [Fact]
        public void BiasGoesThroughTheOptimiser()
        {
            _factory.CurrentPropertySet.Use(_factory.Adam());
            var layer = (IFeedForward)_factory.CreateFeedForward(3, 2);
            using var error = CreateError();
            layer.UpdateBias(error, new MockLearningContext { LearningRate = 0.1f, CurrentEpoch = 1 });

            // Adam's first step is the learning rate in the error's direction, whatever the error's size
            var bias = layer.Bias.Segment.ToNewArray();
            bias[0].Should().BeApproximately(0.1f, 1e-3f);
            bias[1].Should().BeApproximately(-0.1f, 1e-3f);
        }

        [Fact]
        public void BiasGoesThroughTheDefaultOptimiser()
        {
            var layer = (IFeedForward)_factory.CreateFeedForward(3, 2);
            using var error = CreateError();
            layer.UpdateBias(error, new MockLearningContext { LearningRate = 0.1f, CurrentEpoch = 1 });

            // RMSProp (decay 0.9): the first step is the learning rate / sqrt(1 - decay) in the error's direction
            var step = 0.1f / System.MathF.Sqrt(0.1f);
            var bias = layer.Bias.Segment.ToNewArray();
            bias[0].Should().BeApproximately(step, 1e-3f);
            bias[1].Should().BeApproximately(-step, 1e-3f);
        }

        /// <summary>An optimiser set as an OBJECT: plain gradient descent that notes the shape of every matrix it is handed</summary>
        sealed class Recording : IGradientDescentOptimisation
        {
            public readonly List<(uint Rows, uint Columns)> Seen = [];

            public void Update(IMatrix<float> source, IMatrix<float> delta, ILearningContext context)
            {
                Seen.Add((source.RowCount, source.ColumnCount));
                source.AddInPlace(delta, 1f, context.LearningRate);
            }

            public void Dispose() { }
            public void WriteTo(BinaryWriter writer) { }
            public void ReadFrom(GraphFactory factory, BinaryReader reader) { }
        }

        [Theory]
        [InlineData(false)]
        [InlineData(true)]
        public void AnOptimiserObjectIsNotSharedWithTheBias(bool dropConnect)
        {
            // one object, set directly, is handed to every layer's weights: if it keeps state, a bias (another shape) must not be mixed in
            var recording = new Recording();
            _factory.CurrentPropertySet.TemplateGradientDescentDescriptor = null;
            _factory.CurrentPropertySet.Use(recording);
            var layer = (IFeedForward)(dropConnect ? _factory.CreateDropConnect(0.5f, 3, 2) : _factory.CreateFeedForward(3, 2));
            var learningContext = new MockLearningContext { LearningRate = 0.1f, CurrentEpoch = 1 };

            using var weightDelta = _cpu.CreateMatrix(3, 2, (_, _) => 1f);
            layer.UpdateWeights(weightDelta, learningContext);
            using var error = CreateError();
            layer.UpdateBias(error, learningContext);

            // the weights went through the object, the bias did not: it took a plain gradient descent step
            recording.Seen.Should().Equal((3u, 2u));
            var bias = layer.Bias.Segment.ToNewArray();
            bias[0].Should().BeApproximately(0.05f, 1e-6f);
            bias[1].Should().BeApproximately(-2f, 1e-5f);
        }

        [Fact]
        public void AnOptimiserObjectUnderATemplateIsNotSharedWithTheBias()
        {
            // the factory's default RMSProp around the object for the weights; around plain gradient descent for the bias
            var recording = new Recording();
            _factory.CurrentPropertySet.Use(recording);
            var layer = (IFeedForward)_factory.CreateFeedForward(3, 2);
            var learningContext = new MockLearningContext { LearningRate = 0.1f, CurrentEpoch = 1 };

            using var weightDelta = _cpu.CreateMatrix(3, 2, (_, _) => 1f);
            layer.UpdateWeights(weightDelta, learningContext);
            using var error = CreateError();
            layer.UpdateBias(error, learningContext);

            recording.Seen.Should().Equal((3u, 2u));
            var step = 0.1f / System.MathF.Sqrt(0.1f);
            var bias = layer.Bias.Segment.ToNewArray();
            bias[0].Should().BeApproximately(step, 1e-3f);
            bias[1].Should().BeApproximately(-step, 1e-3f);
        }

        [Fact]
        public void DropConnectBiasGoesThroughTheOptimiser()
        {
            _factory.CurrentPropertySet.Use(_factory.Adam());
            var layer = (IFeedForward)_factory.CreateDropConnect(0.5f, 3, 2);
            using var error = CreateError();
            layer.UpdateBias(error, new MockLearningContext { LearningRate = 0.1f, CurrentEpoch = 1 });

            var bias = layer.Bias.Segment.ToNewArray();
            bias[0].Should().BeApproximately(0.1f, 1e-3f);
            bias[1].Should().BeApproximately(-0.1f, 1e-3f);
        }
    }
}
