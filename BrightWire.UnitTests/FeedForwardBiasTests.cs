using System.Collections.Generic;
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

        /// <summary>
        /// An optimiser that notes the shape of every matrix it is handed and how often it was disposed. On its own it is plain
        /// gradient descent; made around another optimiser it passes the update on to it and, as RMSProp and Adam do, does not dispose it
        /// </summary>
        sealed class Recording(IGradientDescentOptimisation? inside = null) : IGradientDescentOptimisation
        {
            public readonly List<(uint Rows, uint Columns)> Seen = [];
            public IGradientDescentOptimisation? Inside { get; } = inside;

            public void Update(IMatrix<float> source, IMatrix<float> delta, ILearningContext context)
            {
                Seen.Add((source.RowCount, source.ColumnCount));
                if (Inside != null)
                    Inside.Update(source, delta, context);
                else
                    source.AddInPlace(delta, 1f, context.LearningRate);
            }

            public int Disposed { get; private set; }

            /// <summary>Set to have Dispose throw (after it was counted)</summary>
            public bool FailsOnDispose { get; set; }

            /// <summary>Set to have this optimiser compare equal to every other one</summary>
            public bool EqualsAny { get; init; }

            public void Dispose()
            {
                ++Disposed;
                if (FailsOnDispose)
                    throw new System.InvalidOperationException("Dispose failed");
            }

            public override bool Equals(object? obj) => EqualsAny ? obj is Recording : ReferenceEquals(this, obj);
            public override int GetHashCode() => EqualsAny ? 0 : System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(this);
            public void WriteTo(BinaryWriter writer) { }
            public void ReadFrom(GraphFactory factory, BinaryReader reader) { }
        }

        /// <summary>Makes one such optimiser around the one it is given for every matrix a layer asks one for, as the factory's own RMSProp and Adam are made</summary>
        sealed class RecordingDescriptor : ICreateTemplateBasedGradientDescent
        {
            public readonly List<(Recording Optimiser, uint Rows, uint Columns)> Made = [];
            public bool EqualsAny { get; init; }

            public IGradientDescentOptimisation Create(IGradientDescentOptimisation prev, IMatrix<float> template, IPropertySet propertySet)
            {
                var ret = new Recording(prev) { EqualsAny = EqualsAny };
                Made.Add((ret, template.RowCount, template.ColumnCount));
                return ret;
            }
        }

        /// <summary>Makes one such optimiser each time it is asked (Use(ICreateGradientDescent)): the one a template's optimiser is then made around</summary>
        sealed class RecordingMaker : ICreateGradientDescent
        {
            public readonly List<Recording> Made = [];
            public bool EqualsAny { get; init; }

            public IGradientDescentOptimisation Create(IPropertySet propertySet)
            {
                var ret = new Recording { EqualsAny = EqualsAny };
                Made.Add(ret);
                return ret;
            }
        }

        [Theory]
        [InlineData(false)]
        [InlineData(true)]
        public void DisposingTheLayerDisposesItsOptimisers(bool dropConnect)
        {
            var descriptor = new RecordingDescriptor();
            _factory.CurrentPropertySet.Use(descriptor);
            var layer = dropConnect ? _factory.CreateDropConnect(0.5f, 3, 2) : _factory.CreateFeedForward(3, 2);
            var other = _factory.CreateFeedForward(3, 2);

            // two were made for the layer, for its weights (3 x 2) and for its bias (1 x 2), and two for another layer
            descriptor.Made.Select(m => (m.Rows, m.Columns)).Should().Equal((3u, 2u), (1u, 2u), (3u, 2u), (1u, 2u));

            // both of the layer's own go with it, and none of the other layer's
            layer.Dispose();
            descriptor.Made.Select(m => m.Optimiser.Disposed).Should().Equal(1, 1, 0, 0);
            other.Dispose();
            descriptor.Made.Select(m => m.Optimiser.Disposed).Should().Equal(1, 1, 1, 1);
        }

        [Fact]
        public void ALayerMadeFromItsSavedStateDisposesItsOptimisersToo()
        {
            var descriptor = new RecordingDescriptor();
            _factory.CurrentPropertySet.Use(descriptor);
            var layer = _factory.CreateFeedForward(3, 2);

            // the third and fourth are made when the saved state is read
            var restored = _factory.Create(layer.SerialiseTo(null, null, null));
            descriptor.Made.Select(m => (m.Rows, m.Columns)).Should().Equal((3u, 2u), (1u, 2u), (3u, 2u), (1u, 2u));

            restored.Dispose();
            descriptor.Made.Select(m => m.Optimiser.Disposed).Should().Equal(0, 0, 1, 1);
        }

        [Theory]
        [InlineData(false)]
        [InlineData(true)]
        public void AnOptimiserObjectThatLayersShareIsNotDisposedWithALayer(bool dropConnect)
        {
            // one object, set directly and without an optimiser around it: both layers' weights are updated by that same object
            var shared = new Recording();
            _factory.CurrentPropertySet.TemplateGradientDescentDescriptor = null;
            _factory.CurrentPropertySet.Use(shared);
            var layer = dropConnect ? _factory.CreateDropConnect(0.5f, 3, 2) : _factory.CreateFeedForward(3, 2);
            var other = (IFeedForward)_factory.CreateFeedForward(3, 2);

            layer.Dispose();
            shared.Disposed.Should().Be(0);

            // and it goes on working for the other layer
            using var weightDelta = _cpu.CreateMatrix(3, 2, (_, _) => 1f);
            other.UpdateWeights(weightDelta, new MockLearningContext { LearningRate = 0.1f, CurrentEpoch = 1 });
            shared.Seen.Should().Equal((3u, 2u));
        }

        [Fact]
        public void AnOptimiserAroundASharedObjectIsDisposedAndTheObjectIsNot()
        {
            // the layer's weights get an optimiser of their own made around the shared object (as RMSProp or Adam would be)
            var shared = new Recording();
            var descriptor = new RecordingDescriptor();
            _factory.CurrentPropertySet.Use(descriptor);
            _factory.CurrentPropertySet.Use(shared);
            var layer = _factory.CreateFeedForward(3, 2);
            descriptor.Made.Select(m => (m.Rows, m.Columns)).Should().Equal((3u, 2u), (1u, 2u));

            // the weights' optimiser has the shared object inside it; the bias's has not
            descriptor.Made[0].Optimiser.Inside.Should().BeSameAs(shared);
            descriptor.Made[1].Optimiser.Inside.Should().NotBeSameAs(shared);

            layer.Dispose();
            descriptor.Made.Select(m => m.Optimiser.Disposed).Should().Equal(1, 1);
            shared.Disposed.Should().Be(0);
        }

        [Theory]
        [InlineData(false)]
        [InlineData(true)]
        public void UnderRmsPropAnOptimiserMadeForTheLayerIsDisposedAndASharedObjectIsNot(bool dropConnect)
        {
            // the factory's default RMSProp stays, around whatever is set here. First a descriptor: it makes an optimiser for the weights
            // and one for the bias, each inside an RMSProp that does not dispose it
            var maker = new RecordingMaker();
            _factory.CurrentPropertySet.Use(maker);
            var first = dropConnect ? _factory.CreateDropConnect(0.5f, 3, 2) : _factory.CreateFeedForward(3, 2);
            maker.Made.Should().HaveCount(2);

            // then an object set directly, which comes before the descriptor: inside the RMSProp of the second layer's weights (the bias
            // gets plain gradient descent inside its RMSProp), so nothing more is made
            var shared = new Recording();
            _factory.CurrentPropertySet.Use(shared);
            var second = dropConnect ? _factory.CreateDropConnect(0.5f, 3, 2) : _factory.CreateFeedForward(3, 2);
            var third = (IFeedForward)_factory.CreateFeedForward(3, 2);
            maker.Made.Should().HaveCount(2);

            // both layers do their updates through what is inside RMSProp
            var learningContext = new MockLearningContext { LearningRate = 0.1f, CurrentEpoch = 1 };
            using var weightDelta = _cpu.CreateMatrix(3, 2, (_, _) => 1f);
            using var error = CreateError();
            ((IFeedForward)first).UpdateWeights(weightDelta, learningContext);
            ((IFeedForward)first).UpdateBias(error, learningContext);
            ((IFeedForward)second).UpdateWeights(weightDelta, learningContext);
            maker.Made.Select(m => m.Seen.Single()).Should().Equal((3u, 2u), (1u, 2u));
            shared.Seen.Should().Equal((3u, 2u));

            // the first layer's two go with it, once however often it is disposed
            first.Dispose();
            first.Dispose();
            maker.Made.Select(m => m.Disposed).Should().Equal(1, 1);

            // the shared object stays, and goes on working for the third layer
            second.Dispose();
            shared.Disposed.Should().Be(0);
            third.UpdateWeights(weightDelta, learningContext);
            shared.Seen.Should().Equal((3u, 2u), (3u, 2u));
            maker.Made.Select(m => m.Disposed).Should().Equal(1, 1);
        }

        [Fact]
        public void BothAnOptimiserAndTheOneInsideItAreDisposed()
        {
            // one made by a descriptor inside one made by a template descriptor, for the weights and for the bias
            var maker = new RecordingMaker();
            var descriptor = new RecordingDescriptor();
            _factory.CurrentPropertySet.Use(maker);
            _factory.CurrentPropertySet.Use(descriptor);
            var layer = _factory.CreateFeedForward(3, 2);
            var other = _factory.CreateFeedForward(3, 2);
            descriptor.Made.Select(m => m.Optimiser.Inside).Should().Equal(maker.Made);
            maker.Made.Should().HaveCount(4);

            // all four of the layer go with it, and none of the other layer
            layer.Dispose();
            descriptor.Made.Select(m => m.Optimiser.Disposed).Should().Equal(1, 1, 0, 0);
            maker.Made.Select(m => m.Disposed).Should().Equal(1, 1, 0, 0);
        }

        [Fact]
        public void OptimisersThatCompareEqualAreEachDisposed()
        {
            // the one inside and the one around it are different objects that say they are equal: each holds its own
            var maker = new RecordingMaker { EqualsAny = true };
            var descriptor = new RecordingDescriptor { EqualsAny = true };
            _factory.CurrentPropertySet.Use(maker);
            _factory.CurrentPropertySet.Use(descriptor);
            var layer = _factory.CreateFeedForward(3, 2);
            maker.Made[0].Equals(descriptor.Made[0].Optimiser).Should().BeTrue();

            layer.Dispose();
            descriptor.Made.Select(m => m.Optimiser.Disposed).Should().Equal(1, 1);
            maker.Made.Select(m => m.Disposed).Should().Equal(1, 1);
        }

        [Fact]
        public void AnOptimiserThatFailsToDisposeDoesNotKeepTheOthersFromIt()
        {
            // four are the layer's own; the first to be disposed (the one around the weights' optimiser) throws
            var maker = new RecordingMaker();
            var descriptor = new RecordingDescriptor();
            _factory.CurrentPropertySet.Use(maker);
            _factory.CurrentPropertySet.Use(descriptor);
            var layer = _factory.CreateFeedForward(3, 2);
            descriptor.Made[0].Optimiser.FailsOnDispose = true;

            // what it threw comes out as it was thrown, after the other three were disposed
            var dispose = () => layer.Dispose();
            dispose.Should().Throw<System.InvalidOperationException>().WithMessage("Dispose failed");
            descriptor.Made.Select(m => m.Optimiser.Disposed).Should().Equal(1, 1);
            maker.Made.Select(m => m.Disposed).Should().Equal(1, 1);
        }

        [Fact]
        public void SeveralOptimisersThatFailToDisposeAreReportedTogether()
        {
            var maker = new RecordingMaker();
            var descriptor = new RecordingDescriptor();
            _factory.CurrentPropertySet.Use(maker);
            _factory.CurrentPropertySet.Use(descriptor);
            var layer = _factory.CreateFeedForward(3, 2);
            descriptor.Made[0].Optimiser.FailsOnDispose = true;
            maker.Made[1].FailsOnDispose = true;

            var dispose = () => layer.Dispose();
            dispose.Should().Throw<System.AggregateException>().Which.InnerExceptions.Should().HaveCount(2);
            descriptor.Made.Select(m => m.Optimiser.Disposed).Should().Equal(1, 1);
            maker.Made.Select(m => m.Disposed).Should().Equal(1, 1);
        }

        [Fact]
        public void ALayerMadeFromItsSavedStateDisposesTheOptimisersInsideToo()
        {
            var maker = new RecordingMaker();
            _factory.CurrentPropertySet.Use(maker);
            var layer = _factory.CreateFeedForward(3, 2);

            // the third and fourth are made, inside the default RMSProp, when the saved state is read
            var restored = _factory.Create(layer.SerialiseTo(null, null, null));
            maker.Made.Should().HaveCount(4);

            restored.Dispose();
            maker.Made.Select(m => m.Disposed).Should().Equal(0, 0, 1, 1);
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
