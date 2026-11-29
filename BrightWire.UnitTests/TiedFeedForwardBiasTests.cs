using System.Collections.Generic;
using System.Linq;
using BrightData;
using BrightData.UnitTests.Helper;
using BrightWire.ExecutionGraph;
using BrightWire.ExecutionGraph.Node;
using BrightWire.UnitTests.Helper;
using AwesomeAssertions;
using Xunit;

namespace BrightWire.UnitTests
{
    /// <summary>
    /// The bias of a layer with tied weights is updated as a feed forward layer's is: by the batch's mean error, through the optimiser
    /// </summary>
    public class TiedFeedForwardBiasTests : CpuBase
    {
        readonly GraphFactory _factory;

        public TiedFeedForwardBiasTests()
        {
            _factory = new GraphFactory(_cpu);
        }

        // four rows (not three, the number of outputs) whose mean error is 0.5, -20 and 2
        IMatrix<float> CreateError() => _cpu.CreateMatrix(4, 3, (_, j) => j == 0 ? 0.5f : j == 1 ? -20f : 2f);

        // a layer of 3 inputs and 2 outputs, and the layer tied to it: 2 inputs, 3 outputs and a bias of 3
        (IFeedForward Layer, NodeBase Tied) CreateLayers()
        {
            var layer = (IFeedForward)_factory.CreateFeedForward(3, 2);
            return (layer, _factory.CreateTiedFeedForward(layer));
        }

        // the bias is what the layer makes of an input of zeroes
        float[] ReadBias(NodeBase tied)
        {
            var context = new TestingContext(_cpu);
            using var input = _cpu.CreateMatrix(1, 2, (_, _) => 0f);
            tied.Forward(input.AsGraphData(), context);
            return context.Forward.First().Item1.Data.GetMatrix().Segment.ToNewArray();
        }

        void UpdateBias(NodeBase tied)
        {
            using var error = CreateError();
            tied.ApplyError(NodeErrorType.Bias, error, new MockLearningContext { LearningRate = 0.1f, CurrentEpoch = 1 });
        }

        [Fact]
        public void BiasFollowsTheBatchMeanWithoutAnOptimiser()
        {
            // a graph factory's own default is RMSProp: take it away
            _factory.CurrentPropertySet.TemplateGradientDescentDescriptor = null;
            var (_, tied) = CreateLayers();
            UpdateBias(tied);

            // learning rate x the batch's mean error
            var bias = ReadBias(tied);
            bias[0].Should().BeApproximately(0.05f, 1e-6f);
            bias[1].Should().BeApproximately(-2f, 1e-5f);
            bias[2].Should().BeApproximately(0.2f, 1e-6f);
        }

        [Fact]
        public void BiasGoesThroughTheOptimiser()
        {
            _factory.CurrentPropertySet.Use(_factory.Adam());
            var (_, tied) = CreateLayers();
            UpdateBias(tied);

            // Adam's first step is the learning rate in the error's direction, whatever the error's size
            var bias = ReadBias(tied);
            bias[0].Should().BeApproximately(0.1f, 1e-3f);
            bias[1].Should().BeApproximately(-0.1f, 1e-3f);
            bias[2].Should().BeApproximately(0.1f, 1e-3f);
        }

        [Fact]
        public void BiasGoesThroughTheDefaultOptimiser()
        {
            var (_, tied) = CreateLayers();
            UpdateBias(tied);

            // RMSProp (decay 0.9): the first step is the learning rate / sqrt(1 - decay) in the error's direction
            var step = 0.1f / System.MathF.Sqrt(0.1f);
            var bias = ReadBias(tied);
            bias[0].Should().BeApproximately(step, 1e-3f);
            bias[1].Should().BeApproximately(-step, 1e-3f);
            bias[2].Should().BeApproximately(step, 1e-3f);
        }

        [Fact]
        public void ALayerMadeFromItsSavedStateHasAnOptimiserToo()
        {
            _factory.CurrentPropertySet.Use(_factory.Adam());
            var (layer, tied) = CreateLayers();

            // made as a saved graph's nodes are: without a constructor, from the saved state, then pointed at the layer it is tied to
            var restored = _factory.Create(tied.SerialiseTo(null, null, null));
            restored.OnDeserialise(new Dictionary<string, NodeBase> { [layer.Id] = (NodeBase)layer });
            UpdateBias(restored);

            var bias = ReadBias(restored);
            bias[0].Should().BeApproximately(0.1f, 1e-3f);
            bias[1].Should().BeApproximately(-0.1f, 1e-3f);
            bias[2].Should().BeApproximately(0.1f, 1e-3f);
        }

        /// <summary>An optimiser that counts how often it was disposed, and knows the shape it was made for</summary>
        sealed class Disposable(uint rows, uint columns) : IGradientDescentOptimisation
        {
            public (uint Rows, uint Columns) Shape { get; } = (rows, columns);
            public int Disposed { get; private set; }

            public void Update(IMatrix<float> source, IMatrix<float> delta, ILearningContext context) => source.AddInPlace(delta, 1f, context.LearningRate);
            public void Dispose() => ++Disposed;
            public void WriteTo(System.IO.BinaryWriter writer) { }
            public void ReadFrom(GraphFactory factory, System.IO.BinaryReader reader) { }
        }

        /// <summary>Makes one such optimiser for every matrix a layer asks one for, as the factory's own RMSProp and Adam are made</summary>
        sealed class DisposableDescriptor : ICreateTemplateBasedGradientDescent
        {
            public readonly List<Disposable> Made = [];

            public IGradientDescentOptimisation Create(IGradientDescentOptimisation prev, IMatrix<float> template, IPropertySet propertySet)
            {
                var ret = new Disposable(template.RowCount, template.ColumnCount);
                Made.Add(ret);
                return ret;
            }
        }

        /// <summary>Makes one such optimiser each time it is asked (Use(ICreateGradientDescent)): the one a template's optimiser is then made around</summary>
        sealed class DisposableMaker : ICreateGradientDescent
        {
            public readonly List<Disposable> Made = [];

            public IGradientDescentOptimisation Create(IPropertySet propertySet)
            {
                var ret = new Disposable(0, 0);
                Made.Add(ret);
                return ret;
            }
        }

        [Fact]
        public void DisposingTheLayerDisposesTheOptimiserInsideItsBiasOptimiser()
        {
            // the factory's default RMSProp is made around what the descriptor makes, and does not dispose it
            var maker = new DisposableMaker();
            _factory.CurrentPropertySet.Use(maker);
            var (_, tied) = CreateLayers();

            // three were made: for the layer's weights and bias, and for the tied layer's bias
            maker.Made.Should().HaveCount(3);

            // the tied layer disposes its own, once however often it is disposed, and none of the layer it is tied to
            tied.Dispose();
            tied.Dispose();
            maker.Made.Select(o => o.Disposed).Should().Equal(0, 0, 1);
        }

        [Fact]
        public void DisposingTheLayerDisposesItsBiasOptimiser()
        {
            var descriptor = new DisposableDescriptor();
            _factory.CurrentPropertySet.Use(descriptor);
            var (_, tied) = CreateLayers();

            // three were made: for the layer's weights (3 x 2) and bias (1 x 2), and for the tied layer's bias (1 x 3)
            descriptor.Made.Select(o => o.Shape).Should().Equal((3u, 2u), (1u, 2u), (1u, 3u));

            // the tied layer disposes its own, once however often it is disposed, and none of the layer it is tied to
            tied.Dispose();
            tied.Dispose();
            descriptor.Made.Select(o => o.Disposed).Should().Equal(0, 0, 1);
        }

        [Fact]
        public void ALayerMadeFromItsSavedStateDisposesItsBiasOptimiserToo()
        {
            var descriptor = new DisposableDescriptor();
            _factory.CurrentPropertySet.Use(descriptor);
            var (_, tied) = CreateLayers();

            // the fourth is made when the saved state is read
            var restored = _factory.Create(tied.SerialiseTo(null, null, null));
            descriptor.Made.Select(o => o.Shape).Should().Equal((3u, 2u), (1u, 2u), (1u, 3u), (1u, 3u));

            restored.Dispose();
            descriptor.Made.Select(o => o.Disposed).Should().Equal(0, 0, 0, 1);
        }
    }
}
