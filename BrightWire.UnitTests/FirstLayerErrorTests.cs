using System.Threading.Tasks;
using BrightData;
using BrightData.UnitTests.Helper;
using BrightWire.ExecutionGraph;
using BrightWire.ExecutionGraph.Engine.Helper;
using BrightWire.ExecutionGraph.Helper;
using BrightWire.ExecutionGraph.Node;
using AwesomeAssertions;
using Xunit;

namespace BrightWire.UnitTests
{
    /// <summary>
    /// With the training option SkipInputError a feed forward layer does not compute the error for its input when nothing before
    /// it can use that error (the first layer of a network), and what the network learns is the same either way. Without the
    /// option (the default) the error at the start of the graph is there to be read, as it always was.
    /// </summary>
    public class FirstLayerErrorTests : UnitTestBase
    {
        /// <summary>Passes its signal on unchanged, and back-propagates: a node the layer after it must hand its error to</summary>
        sealed class PassOn() : NodeBase(null)
        {
            sealed class Backpropagation(PassOn source) : SingleBackpropagationBase<PassOn>(source)
            {
                protected override IGraphData Backpropagate(IGraphData errorSignal, IGraphContext context)
                {
                    _source.Received = errorSignal.HasValue ? (errorSignal.Rows, errorSignal.Columns) : null;
                    _source.Calls++;
                    return errorSignal;
                }
            }

            public (uint Rows, uint Columns)? Received;
            public int Calls;

            public override (NodeBase FromNode, IGraphData Output, System.Func<IBackpropagate>? BackProp) ForwardSingleStep(IGraphData signal, uint channel, IGraphContext context, NodeBase? source)
                => (this, signal, () => new Backpropagation(this));
        }

        static async Task<(IGraphTrainingEngine Engine, BrightDataContext Context)> Build(PassOn? before)
        {
            var context = new BrightDataContext(null, 0);
            var builder = context.CreateTableBuilder();
            builder.CreateColumn(BrightDataType.Float, "x1");
            builder.CreateColumn(BrightDataType.Float, "x2");
            builder.CreateColumn(BrightDataType.Float, "y").MetaData.SetTarget(true);
            for (var i = 1; i <= 8; i++)
                builder.AddRow(i * 0.1f, 1f - i * 0.05f, i * 0.2f);
            var table = await builder.BuildInMemory();

            var graph = context.CreateGraphFactory();
            graph.CurrentPropertySet.Use(graph.GradientDescent.Adam).Use(graph.WeightInitialisation.Gaussian);
            var data = await graph.CreateDataSource(table);
            var engine = graph.CreateTrainingEngine(data, graph.ErrorMetric.Quadratic, 0.05f, 4);
            var wire = graph.Connect(engine);
            if (before != null)
                wire = wire.Add(before);
            wire.AddFeedForward(3, "first").Add(graph.TanhActivation()).AddFeedForward(1, "second").AddBackpropagation();
            return (engine, context);
        }

        static IGraphContext RunOneBatch(IGraphTrainingEngine engine, BrightDataContext context, bool sequential, bool skipInputError)
        {
            var lap = context.LinearAlgebraProvider;
            var input = lap.CreateMatrix(4, 2, (i, j) => 0.1f * (i + 1) + 0.3f * j);
            var target = lap.CreateMatrix(4, 1, (i, _) => 0.2f * (i + 1));
            var batch = new MiniBatch([0, 1, 2, 3], engine.DataSource!, input.AsGraphData(), target.AsGraphData(), sequential);
            var graphContext = engine.Create(new GraphExecutionContext(engine) { SkipInputError = skipInputError }, batch.CurrentSequence, engine.LearningContext);
            engine.Start.Forward(GraphData.Null, graphContext);
            return graphContext;
        }

        static float[] Weights(IGraphTrainingEngine engine, string name) => ((IFeedForward)engine.Start.FindByName(name)!).Weight.Segment.ToNewArray();

        [Fact]
        public async Task TheErrorAtTheStartOfTheGraphIsKeptUnlessAskedOtherwise()
        {
            var (engine, context) = await Build(null);
            using var _ = context;
            new GraphExecutionContext(engine).SkipInputError.Should().BeFalse();
            var graphContext = RunOneBatch(engine, context, false, false);

            // the error to the graph's input: 4 rows of the first layer's 2 inputs
            var error = graphContext.ErrorSignal;
            error.Should().NotBeNull();
            error!.HasValue.Should().BeTrue();
            error.Rows.Should().Be(4u);
            error.Columns.Should().Be(2u);
        }

        [Fact]
        public async Task TheFirstLayerSkipsItsInputErrorWhenAsked()
        {
            var (engine, context) = await Build(null);
            using var _ = context;
            var before = Weights(engine, "first");
            var graphContext = RunOneBatch(engine, context, false, true);

            // nothing took the error at the start of the graph
            graphContext.ErrorSignal.Should().BeNull();

            // and the first layer still learns
            engine.LearningContext.ApplyUpdates();
            Weights(engine, "first").Should().NotEqual(before);
        }

        [Fact]
        public async Task ANodeBeforeTheLayerStillGetsItsError()
        {
            var probe = new PassOn();
            var (engine, context) = await Build(probe);
            using var _ = context;
            var graphContext = RunOneBatch(engine, context, false, true);

            // 4 rows of the layer's 2 inputs
            probe.Calls.Should().Be(1);
            probe.Received.Should().Be((4u, 2u));
            graphContext.ErrorSignal.Should().NotBeNull();
        }

        [Fact]
        public async Task ASequentialBatchKeepsTheErrorAtTheStartOfTheGraph()
        {
            var (engine, context) = await Build(null);
            using var _ = context;
            var graphContext = RunOneBatch(engine, context, true, true);

            var error = graphContext.ErrorSignal;
            error.Should().NotBeNull();
            error!.Rows.Should().Be(4u);
            error.Columns.Should().Be(2u);
        }

        /// <summary>Passes its signal on unchanged and does not back-propagate</summary>
        sealed class Plain() : NodeBase(null)
        {
            public override (NodeBase FromNode, IGraphData Output, System.Func<IBackpropagate>? BackProp) ForwardSingleStep(IGraphData signal, uint channel, IGraphContext context, NodeBase? source)
                => (this, signal, null);
        }

        /// <summary>Waits for both of its inputs, passes the first one on unchanged and does not back-propagate</summary>
        sealed class PlainJoin(params WireBuilder[] incoming) : BrightWire.ExecutionGraph.Node.Gate.MultiGateBase(null, incoming)
        {
            protected override (IMatrix<float>? Next, System.Func<IBackpropagate>? BackProp) Activate(IGraphContext context, System.Collections.Generic.List<IncomingChannel> data)
                => (data[0].Data, null);
        }

        [Fact(Timeout = 30000)]
        public async Task BranchesThatSplitAndJoinAreEachLookedAtOnce()
        {
            // between the input and the first layer the signal splits in two and joins again, 48 times over: nothing there
            // back-propagates, and the nodes before each join are reached along every one of 2^48 paths
            const int Joins = 48;
            var context = new BrightDataContext(null, 0);
            using var _ = context;
            var builder = context.CreateTableBuilder();
            builder.CreateColumn(BrightDataType.Float, "x1");
            builder.CreateColumn(BrightDataType.Float, "x2");
            builder.CreateColumn(BrightDataType.Float, "y").MetaData.SetTarget(true);
            for (var i = 1; i <= 8; i++)
                builder.AddRow(i * 0.1f, 1f - i * 0.05f, i * 0.2f);
            var table = await builder.BuildInMemory();

            var graph = context.CreateGraphFactory();
            graph.CurrentPropertySet.Use(graph.GradientDescent.Adam).Use(graph.WeightInitialisation.Gaussian);
            var data = await graph.CreateDataSource(table);
            var engine = graph.CreateTrainingEngine(data, graph.ErrorMetric.Quadratic, 0.05f, 4);
            var wire = graph.Connect(engine);
            for (var i = 0; i < Joins; i++) {
                var left = graph.Connect(wire.CurrentSize, wire.LastNode!).Add(new Plain());
                var right = graph.Connect(wire.CurrentSize, wire.LastNode!).Add(new Plain());
                var join = new PlainJoin(left, right);
                left.LastNode!.Output.Add(new WireToNode(join));
                right.LastNode!.Output.Add(new WireToNode(join, 1));
                wire = graph.Connect(wire.CurrentSize, join);
            }
            wire.AddFeedForward(3, "first").Add(graph.TanhActivation()).AddFeedForward(1, "second").AddBackpropagation();

            // with the option the first layer asks whether anything before it back-propagates: nothing does
            var before = Weights(engine, "first");
            var graphContext = await Task.Run(() => RunOneBatch(engine, context, false, true));
            graphContext.ErrorSignal.Should().BeNull();
            engine.LearningContext.ApplyUpdates();
            Weights(engine, "first").Should().NotEqual(before);
        }

        [Fact]
        public async Task SkippingTheErrorChangesNothingThatIsLearned()
        {
            // the same network from the same seed, once trained with the option and once without
            var (skipping, skippingContext) = await Build(null);
            var (keeping, keepingContext) = await Build(null);
            using var first = skippingContext;
            using var second = keepingContext;
            Weights(keeping, "first").Should().Equal(Weights(skipping, "first"));

            var skippingExecution = new GraphExecutionContext(skipping) { SkipInputError = true };
            var keepingExecution = new GraphExecutionContext(keeping);
            for (var epoch = 0; epoch < 6; epoch++) {
                await skipping.Train(skippingExecution);
                await keeping.Train(keepingExecution);
            }

            Weights(keeping, "first").Should().Equal(Weights(skipping, "first"));
            Weights(keeping, "second").Should().Equal(Weights(skipping, "second"));
        }
    }
}
