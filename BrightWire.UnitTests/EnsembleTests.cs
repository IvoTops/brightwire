using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using BrightData;
using BrightData.Buffer.Vectorisation;
using BrightData.LinearAlgebra;
using BrightWire.ExecutionGraph;
using BrightWire.ExecutionGraph.Engine.Helper;
using BrightWire.ExecutionGraph.Helper;
using BrightWire.ExecutionGraph.Node;
using BrightWire.Models;
using BrightWire.UnitTests.Helper;
using AwesomeAssertions;
using Xunit;

namespace BrightWire.UnitTests
{
    /// <summary>
    /// The ensemble nodes TabM is made of (GraphFactory.CreateBatchEnsembleFeedForward, CreateEnsembleLinear, CreateEnsembleMean,
    /// CreatePiecewiseLinearEmbeddings, ErrorMetric.PerMember, WireBuilder.AddTabM): a forward pass against the formulas written
    /// out here in double precision, every error a backward pass hands out against the slope measured by moving the value a
    /// little either way, how the matrices start, saving and loading, and small networks trained by the engine.
    /// </summary>
    public class EnsembleTests : IDisposable
    {
        const uint Members = 3, Rows = 4, InputSize = 5, OutputSize = 2;
        readonly BrightDataContext _context = new(null, 0);
        readonly LinearAlgebraProvider<float> _lap;
        readonly GraphFactory _factory;

        public EnsembleTests()
        {
            _lap = _context.LinearAlgebraProvider;
            _factory = new GraphFactory(_lap);

            // plain gradient descent: an optimiser has no part in the passes checked here
            _factory.CurrentPropertySet.TemplateGradientDescentDescriptor = null;
        }

        public void Dispose()
        {
            GC.SuppressFinalize(this);
            _context.Dispose();
        }

        // ---- helpers -------------------------------------------------------------------------------------------------------------

        /// <summary>A matrix as [row, column] (its memory is column major)</summary>
        static double[,] ToArray(IMatrix<float> matrix)
        {
            var rows = (int)matrix.RowCount;
            var columns = (int)matrix.ColumnCount;
            var values = matrix.Segment.ToNewArray();
            var ret = new double[rows, columns];
            for (var j = 0; j < columns; j++) {
                for (var i = 0; i < rows; i++)
                    ret[i, j] = values[j * rows + i];
            }
            return ret;
        }

        /// <summary>Draws between -1 and 1 into a matrix, the same for the same seed</summary>
        static void Fill(IMatrix<float> matrix, int seed)
        {
            var random = new Random(seed);
            var values = new float[matrix.Segment.Size];
            for (var i = 0; i < values.Length; i++)
                values[i] = 2f * random.NextSingle() - 1f;
            matrix.Segment.CopyFrom(values);
        }

        IMatrix<float> RandomMatrix(uint rows, uint columns, int seed)
        {
            var ret = _lap.CreateMatrix(rows, columns, false);
            Fill(ret, seed);
            return ret;
        }

        static float[] Weights(int count, int seed)
        {
            var random = new Random(seed);
            return Enumerable.Range(0, count).Select(_ => 2f * random.NextSingle() - 1f).ToArray();
        }

        static NodeBase[] PartsOf(NodeBase node) => ((INodeWithParts)node).Parts.ToArray();

        /// <summary>A training pass's output (the caller's to dispose) and its backward step</summary>
        (IMatrix<float> Output, IBackpropagate Backward, TestingContext Context) Forward(NodeBase node, IMatrix<float> x)
        {
            var context = new TestingContext(_lap);
            node.Forward(x.AsGraphData(), context);
            var (history, backward) = context.Forward.Single();
            return (history.Data.GetMatrix(), backward, context);
        }

        /// <summary>What a node makes of x outside training (no learning context)</summary>
        IMatrix<float> Execute(NodeBase node, IMatrix<float> x)
        {
            var context = new ExecutionOnlyContext(_lap);
            node.Forward(x.AsGraphData(), context);
            context.BackwardSteps.Should().Be(0);
            return context.Output!;
        }

        /// <summary>A context without a learning context, as the execution engine's</summary>
        sealed class ExecutionOnlyContext(LinearAlgebraProvider<float> lap) : IGraphContext
        {
            readonly TestingContext _inner = new(lap);
            public IMatrix<float>? Output;
            public int BackwardSteps;

            public void Dispose() { }
            public IGraphData Data { get; set; } = null!;
            public GraphExecutionContext ExecutionContext => _inner.ExecutionContext;
            public ILearningContext? LearningContext => null;
            public MiniBatch.Sequence BatchSequence => _inner.BatchSequence;
            public void AddForwardHistory(NodeBase source, IGraphData data, Func<IBackpropagate>? callback, params NodeBase[] prev)
            {
                Output = data.GetMatrix();
                if (callback != null)
                    ++BackwardSteps;
            }
            public IGraphData? Backpropagate(IGraphData? delta) => throw new NotImplementedException();
            public IGraphData? ErrorSignal => null;
            public void SetOutput(IGraphData data, int channel = 0) => throw new NotImplementedException();
            public IGraphData? GetOutput(int channel = 0) => throw new NotImplementedException();
            IGraphData[] IGraphContext.Output => [];
            public IEnumerable<ExecutionResult> Results => [];
            public void ClearForBackpropagation() => throw new NotImplementedException();
            public void SetData(string name, string type, IGraphData data) => throw new NotImplementedException();
            public IEnumerable<(string Name, IGraphData Data)> GetData(string type) => throw new NotImplementedException();
        }

        static void ShouldBe(IMatrix<float> actual, double[,] expected, double tolerance = 2e-5)
        {
            var values = ToArray(actual);
            values.GetLength(0).Should().Be(expected.GetLength(0));
            values.GetLength(1).Should().Be(expected.GetLength(1));
            for (var i = 0; i < expected.GetLength(0); i++) {
                for (var j = 0; j < expected.GetLength(1); j++)
                    values[i, j].Should().BeApproximately(expected[i, j], tolerance * Math.Max(1, Math.Abs(expected[i, j])), $"row {i}, column {j}");
            }
        }

        /// <summary>The loss the slopes are measured on: the sum of output x weight, so the error handed to the backward pass is the weights</summary>
        double Loss(NodeBase node, IMatrix<float> x, float[] weights)
        {
            var (output, backward, context) = Forward(node, x);
            var values = output.Segment.ToNewArray();
            backward.Dispose();
            output.Dispose();
            foreach (var e in ((MockLearningContext)context.LearningContext).Errors)
                e.Error.Dispose();
            double ret = 0;
            for (var i = 0; i < values.Length; i++)
                ret += (double)values[i] * weights[i];
            return ret;
        }

        void SlopesShouldBe(NodeBase node, IMatrix<float> x, float[] weights, INumericSegment<float> values, double[] errors, string what)
        {
            errors.Length.Should().Be((int)values.Size, what);
            const float step = 0.01f;
            for (uint i = 0; i < values.Size; i++) {
                var value = values[i];
                values[i] = value + step;
                var above = Loss(node, x, weights);
                values[i] = value - step;
                var below = Loss(node, x, weights);
                values[i] = value;
                var slope = (above - below) / (2.0 * step);
                errors[i].Should().BeApproximately(slope, 4e-3 + 0.02 * Math.Abs(slope), $"{what}, value {i}");
            }
        }

        static double[] ErrorOf(MockLearningContext learningContext, NodeBase part)
        {
            var found = learningContext.Errors.Where(e => ReferenceEquals(e.Node, part)).ToList();
            found.Should().HaveCount(1);
            found[0].Type.Should().Be(NodeErrorType.Weight);
            return Array.ConvertAll(((IMatrix<float>)found[0].Error).Segment.ToNewArray(), v => (double)v);
        }

        /// <summary>
        /// A pass with the weights as the output's error: the input's error against its slopes, then each part's error (in the
        /// order of the node's parts) against the slopes of that part's matrix
        /// </summary>
        void ErrorsShouldBeTheSlopes(NodeBase node, IMatrix<float> x, int seed, params IMatrix<float>[] matrices)
        {
            var (output, backward, context) = Forward(node, x);
            var weights = Weights((int)output.Segment.Size, seed);
            using var error = _lap.CreateMatrix(output.RowCount, output.ColumnCount, false);
            error.Segment.CopyFrom(weights);
            var inputError = backward.Backward(error.AsGraphData(), context, [node]).ToList().Single().Signal.GetMatrix();
            ReferenceEquals(inputError, error).Should().BeFalse("the error of the input is a matrix of its own");
            error.Segment.ToNewArray().Should().Equal(weights, "the error handed in is only read");
            inputError.RowCount.Should().Be(x.RowCount);
            inputError.ColumnCount.Should().Be(x.ColumnCount);
            SlopesShouldBe(node, x, weights, x.Segment, Array.ConvertAll(inputError.Segment.ToNewArray(), v => (double)v), "input");
            backward.Dispose();
            output.Dispose();

            var learningContext = (MockLearningContext)context.LearningContext;
            var parts = PartsOf(node);
            parts.Length.Should().Be(matrices.Length);
            learningContext.Errors.Count.Should().Be(parts.Length);
            for (var p = 0; p < parts.Length; p++)
                SlopesShouldBe(node, x, weights, matrices[p].Segment, ErrorOf(learningContext, parts[p]), "part " + p);
        }

        // ---- the shared-weight ensemble layer ------------------------------------------------------------------------------------

        static double[,] Expected(double[,] x, IBatchEnsembleFeedForward layer)
        {
            var w = ToArray(layer.Weight);
            var r = ToArray(layer.InputScale);
            var s = ToArray(layer.OutputScale);
            var b = ToArray(layer.Bias);
            var k = (int)layer.Members;
            var n = layer.HasSharedInput ? x.GetLength(0) : x.GetLength(0) / k;
            var ret = new double[k * n, w.GetLength(1)];
            for (var m = 0; m < k; m++) {
                for (var i = 0; i < n; i++) {
                    var row = layer.HasSharedInput ? i : m * n + i;
                    for (var c = 0; c < w.GetLength(1); c++) {
                        double sum = 0;
                        for (var j = 0; j < w.GetLength(0); j++)
                            sum += x[row, j] * r[m, j] * w[j, c];
                        ret[m * n + i, c] = sum * s[m, c] + b[m, c];
                    }
                }
            }
            return ret;
        }

        (NodeBase Node, IBatchEnsembleFeedForward Layer) FilledLayer(bool sharedInput)
        {
            var node = _factory.CreateBatchEnsembleFeedForward(Members, InputSize, OutputSize, sharedInput, EnsembleScaling.RandomSigns);
            var layer = (IBatchEnsembleFeedForward)node;
            Fill(layer.Weight, 1);
            Fill(layer.InputScale, 2);
            Fill(layer.OutputScale, 3);
            Fill(layer.Bias, 4);
            return (node, layer);
        }

        // a shared input of twice as many rows as the layer has outputs (2) or more goes over the members' weights side by side, one
        // of fewer rows over its rows scaled a member: 4 rows and 1 row are the two ways
        [Theory]
        [InlineData(true, 4)]
        [InlineData(true, 1)]
        [InlineData(false, 4)]
        public void AnEnsembleLayerGivesTheValuesOfItsFormula(bool sharedInput, uint rows)
        {
            var (node, layer) = FilledLayer(sharedInput);
            using var x = RandomMatrix(sharedInput ? rows : rows * Members, InputSize, 5);
            var expected = Expected(ToArray(x), layer);

            var (output, backward, _) = Forward(node, x);
            output.RowCount.Should().Be(rows * Members);
            ShouldBe(output, expected);
            backward.Dispose();
            output.Dispose();
            using var executed = Execute(node, x);
            ShouldBe(executed, expected);
        }

        [Theory]
        [InlineData(true, 4)]
        [InlineData(true, 1)]
        [InlineData(false, 4)]
        public void AnEnsembleLayersErrorsAreTheSlopes(bool sharedInput, uint rows)
        {
            var (node, layer) = FilledLayer(sharedInput);
            using var x = RandomMatrix(sharedInput ? rows : rows * Members, InputSize, 6);
            ErrorsShouldBeTheSlopes(node, x, 7, layer.Weight, layer.InputScale, layer.OutputScale, layer.Bias);
        }

        /// <summary>A training pass with the weights as the output's error: the output, the input's error and each part's error</summary>
        List<float[]> PassOf(NodeBase node, IMatrix<float> x, float[] weights)
        {
            var (output, backward, context) = Forward(node, x);
            var ret = new List<float[]> { output.Segment.ToNewArray() };
            using var error = _lap.CreateMatrix(output.RowCount, output.ColumnCount, false);
            error.Segment.CopyFrom(weights);
            using var inputError = backward.Backward(error.AsGraphData(), context, [node]).ToList().Single().Signal.GetMatrix();
            ret.Add(inputError.Segment.ToNewArray());
            var learningContext = (MockLearningContext)context.LearningContext;
            foreach (var part in PartsOf(node))
                ret.Add(Array.ConvertAll(ErrorOf(learningContext, part), v => (float)v));
            foreach (var e in learningContext.Errors)
                e.Error.Dispose();
            backward.Dispose();
            output.Dispose();
            return ret;
        }

        [Theory]
        [InlineData(1)]
        [InlineData(2)]
        [InlineData(7)]
        public void BothWaysWithASharedInputGiveTheSame(uint rows)
        {
            var (node, _) = FilledLayer(true);
            using var x = RandomMatrix(rows, InputSize, 9);
            var weights = Weights((int)(rows * Members * OutputSize), 10);
            var before = ExecutionGraph.Node.Ensemble.BatchEnsembleFeedForward.SharedInput;
            try {
                ExecutionGraph.Node.Ensemble.BatchEnsembleFeedForward.SharedInput = ExecutionGraph.Node.Ensemble.BatchEnsembleFeedForward.SharedInputWay.MembersWeights;
                var sideBySide = PassOf(node, x, weights);
                using var executedSideBySide = Execute(node, x);
                ExecutionGraph.Node.Ensemble.BatchEnsembleFeedForward.SharedInput = ExecutionGraph.Node.Ensemble.BatchEnsembleFeedForward.SharedInputWay.ScaledRows;
                var scaledRows = PassOf(node, x, weights);
                using var executedScaledRows = Execute(node, x);

                scaledRows.Count.Should().Be(sideBySide.Count);
                for (var i = 0; i < sideBySide.Count; i++) {
                    scaledRows[i].Length.Should().Be(sideBySide[i].Length);
                    for (var v = 0; v < sideBySide[i].Length; v++)
                        scaledRows[i][v].Should().BeApproximately(sideBySide[i][v], 1e-5f * Math.Max(1f, Math.Abs(sideBySide[i][v])), $"result {i}, value {v}");
                }
                for (var v = 0; v < sideBySide[0].Length; v++)
                    executedScaledRows.Segment[v].Should().BeApproximately(executedSideBySide.Segment[v], 1e-5f * Math.Max(1f, Math.Abs(sideBySide[0][v])));
            }
            finally {
                ExecutionGraph.Node.Ensemble.BatchEnsembleFeedForward.SharedInput = before;
            }
        }

        // the layer's own passes run on the provider's threads (LinearAlgebraProvider.MaxDegreeOfParallelism) once they are large
        // enough (EnsembleMath.MinParallelWork): a layer of 8 members, 300 inputs and 200 outputs on 64 rows a member is
        [Theory]
        [InlineData(true, 1)]    // SharedInputWay.MembersWeights
        [InlineData(true, 2)]    // SharedInputWay.ScaledRows
        [InlineData(false, 0)]   // SharedInputWay.ByRows: the members' own rows, scaled
        public void AnEnsembleLayerGivesTheSameNumbersOnAnyNumberOfThreads(bool sharedInput, int wayNumber)
        {
            var way = (ExecutionGraph.Node.Ensemble.BatchEnsembleFeedForward.SharedInputWay)wayNumber;
            const uint members = 8, inputs = 300, outputs = 200, rowsAMember = 64;
            var node = _factory.CreateBatchEnsembleFeedForward(members, inputs, outputs, sharedInput, EnsembleScaling.RandomSigns);
            var layer = (IBatchEnsembleFeedForward)node;
            Fill(layer.Weight, 11);
            Fill(layer.InputScale, 12);
            Fill(layer.OutputScale, 13);
            Fill(layer.Bias, 14);
            using var x = RandomMatrix(sharedInput ? rowsAMember : rowsAMember * members, inputs, 15);
            var weights = Weights((int)(rowsAMember * members * outputs), 16);
            var before = ExecutionGraph.Node.Ensemble.BatchEnsembleFeedForward.SharedInput;
            var threadsBefore = _lap.MaxDegreeOfParallelism;
            try {
                ExecutionGraph.Node.Ensemble.BatchEnsembleFeedForward.SharedInput = way;
                _lap.MaxDegreeOfParallelism = 1;
                var one = PassOf(node, x, weights);
                using var executedOne = Execute(node, x);
                foreach (var threads in new[] { 3, 8 }) {
                    _lap.MaxDegreeOfParallelism = threads;
                    var many = PassOf(node, x, weights);
                    using var executedMany = Execute(node, x);
                    // the output, the input's error and every part's error, to the bit
                    many.Count.Should().Be(one.Count);
                    for (var i = 0; i < one.Count; i++)
                        many[i].Should().Equal(one[i], $"result {i} on {threads} threads");
                    executedMany.Segment.ToNewArray().Should().Equal(executedOne.Segment.ToNewArray());
                }
            }
            finally {
                ExecutionGraph.Node.Ensemble.BatchEnsembleFeedForward.SharedInput = before;
                _lap.MaxDegreeOfParallelism = threadsBefore;
            }
        }

        [Fact]
        public void TheEnsemblePassesKeepToTheThreadLimit()
        {
            // a pass's ranges never run on more threads than allowed, and on the calling thread alone for one
            foreach (var threads in new[] { 1, 2, 4 }) {
                var running = 0;
                var most = 0;
                var seen = new System.Collections.Concurrent.ConcurrentDictionary<int, bool>();
                ExecutionGraph.Node.Ensemble.EnsembleMath.For(64, threads, long.MaxValue, (first, last) => {
                    var now = System.Threading.Interlocked.Increment(ref running);
                    int was;
                    while ((was = most) < now && System.Threading.Interlocked.CompareExchange(ref most, now, was) != was) { }
                    seen[Environment.CurrentManagedThreadId] = true;
                    System.Threading.Thread.Sleep(2);
                    System.Threading.Interlocked.Decrement(ref running);
                });
                most.Should().BeLessThanOrEqualTo(threads);
                if (threads == 1)
                    seen.Keys.Should().Equal(Environment.CurrentManagedThreadId);
            }
            // every item exactly once, also when the items do not divide among the ranges
            var counts = new int[37];
            ExecutionGraph.Node.Ensemble.EnsembleMath.For(37, 4, long.MaxValue, (first, last) => {
                for (var i = first; i < last; i++)
                    System.Threading.Interlocked.Increment(ref counts[i]);
            });
            counts.Should().OnlyContain(c => c == 1);
        }

        [Fact]
        public void AnEnsembleLayerRefusesRowsThatAreNotTheMembers()
        {
            var node = _factory.CreateBatchEnsembleFeedForward(Members, InputSize, OutputSize, false);
            using var x = RandomMatrix(Members * Rows + 1, InputSize, 8);
            var act = () => node.Forward(x.AsGraphData(), new TestingContext(_lap));
            act.Should().Throw<ArgumentException>();
        }

        [Fact]
        public void AnEnsembleLayerStartsAsTabMsDoes()
        {
            // plain inputs: a sign for each input and member; the output scales 1; one bias for all the members; the weight and
            // the bias within 1 / sqrt(inputs)
            var layer = (IBatchEnsembleFeedForward)_factory.CreateBatchEnsembleFeedForward(8, 16, 6, true, EnsembleScaling.RandomSigns);
            var r = layer.InputScale.Segment.ToNewArray();
            r.Should().OnlyContain(v => v == 1f || v == -1f);
            r.Count(v => v == 1f).Should().BeInRange(30, 98);
            layer.OutputScale.Segment.ToNewArray().Should().OnlyContain(v => v == 1f);
            var limit = 1f / MathF.Sqrt(16);
            layer.Weight.Segment.ToNewArray().Should().OnlyContain(v => Math.Abs(v) <= limit);
            layer.Weight.Segment.ToNewArray().Distinct().Count().Should().BeGreaterThan(90);
            var bias = ToArray(layer.Bias);
            for (var c = 0; c < 6; c++) {
                Math.Abs(bias[0, c]).Should().BeLessThanOrEqualTo(limit);
                for (var m = 1; m < 8; m++)
                    bias[m, c].Should().Be(bias[0, c]);
            }
            Enumerable.Range(0, 6).Select(c => bias[0, c]).Distinct().Count().Should().BeGreaterThan(3);

            // after embeddings: a normal draw for each column and member, the same for all the values the column became
            uint[] chunks = [3, 1, 4, 1];
            var embedded = (IBatchEnsembleFeedForward)_factory.CreateBatchEnsembleFeedForward(8, 9, 6, true, EnsembleScaling.Normal, chunks);
            var scales = ToArray(embedded.InputScale);
            for (var m = 0; m < 8; m++) {
                scales[m, 1].Should().Be(scales[m, 0]);
                scales[m, 2].Should().Be(scales[m, 0]);
                scales[m, 5].Should().Be(scales[m, 4]);
                scales[m, 6].Should().Be(scales[m, 4]);
                scales[m, 7].Should().Be(scales[m, 4]);
                new[] { scales[m, 0], scales[m, 3], scales[m, 4], scales[m, 8] }.Distinct().Count().Should().Be(4);
            }
            embedded.InputScale.Segment.ToNewArray().Should().Contain(v => Math.Abs(v) > 1.05f).And.Contain(v => Math.Abs(v) < 0.95f);

            // the layers after the first: every scale 1
            var later = (IBatchEnsembleFeedForward)_factory.CreateBatchEnsembleFeedForward(8, 9, 6, false);
            later.InputScale.Segment.ToNewArray().Should().OnlyContain(v => v == 1f);

            var wrongChunks = () => _factory.CreateBatchEnsembleFeedForward(8, 9, 6, true, EnsembleScaling.Normal, [3, 1, 4]);
            wrongChunks.Should().Throw<ArgumentException>();
        }

        // ---- a linear layer for each member --------------------------------------------------------------------------------------

        static double[,] Expected(double[,] x, IEnsembleLinear layers)
        {
            var w = ToArray(layers.Weight);
            var b = ToArray(layers.Bias);
            var k = (int)layers.Members;
            var outputs = (int)layers.OutputSize;
            var n = x.GetLength(0) / k;
            var ret = new double[k * n, outputs];
            for (var m = 0; m < k; m++) {
                for (var i = 0; i < n; i++) {
                    for (var c = 0; c < outputs; c++) {
                        double sum = b[m, c];
                        for (var j = 0; j < w.GetLength(0); j++)
                            sum += x[m * n + i, j] * w[j, m * outputs + c];
                        ret[m * n + i, c] = sum;
                    }
                }
            }
            return ret;
        }

        [Fact]
        public void EachMembersLinearLayerGivesTheValuesOfItsFormulaAndItsErrorsAreTheSlopes()
        {
            var node = _factory.CreateEnsembleLinear(Members, InputSize, OutputSize);
            var layers = (IEnsembleLinear)node;
            layers.Weight.ColumnCount.Should().Be(Members * OutputSize);
            // as made the members differ
            var fresh = ToArray(layers.Weight);
            fresh[0, 0].Should().NotBe(fresh[0, OutputSize]);
            Fill(layers.Weight, 11);
            Fill(layers.Bias, 12);
            using var x = RandomMatrix(Rows * Members, InputSize, 13);
            var expected = Expected(ToArray(x), layers);

            var (output, backward, _) = Forward(node, x);
            ShouldBe(output, expected);
            backward.Dispose();
            output.Dispose();
            using var executed = Execute(node, x);
            ShouldBe(executed, expected);

            ErrorsShouldBeTheSlopes(node, x, 14, layers.Weight, layers.Bias);
        }

        // ---- the members' mean ----------------------------------------------------------------------------------------------------

        [Fact]
        public void TheMeanIsMadeWhenExecutedAndTheMembersRowsPassWhileTraining()
        {
            var node = _factory.CreateEnsembleMean(Members);
            using var x = RandomMatrix(Rows * Members, OutputSize, 15);
            var values = ToArray(x);
            var expected = new double[Rows, OutputSize];
            for (var i = 0; i < Rows; i++) {
                for (var c = 0; c < OutputSize; c++) {
                    for (var m = 0; m < Members; m++)
                        expected[i, c] += values[m * Rows + i, c] / Members;
                }
            }
            using var executed = Execute(node, x);
            ShouldBe(executed, expected);

            // training: the signal as it is, and no backward step of the node's own (the error passes unchanged)
            var (_, output, backward) = node.ForwardSingleStep(x.AsGraphData(), 0, new TestingContext(_lap), null);
            ReferenceEquals(output.GetMatrix(), x).Should().BeTrue();
            backward.Should().BeNull();

            using var uneven = RandomMatrix(Rows * Members + 1, OutputSize, 16);
            var act = () => Execute(node, uneven);
            act.Should().Throw<ArgumentException>();
        }

        [Fact]
        public void TheMetricOfTheMembersIsTheInnerMetricOfEachMembersRows()
        {
            var metric = _factory.ErrorMetric.PerMember(_factory.ErrorMetric.Quadratic, Members);
            using var output = RandomMatrix(Rows * Members, OutputSize, 17);
            using var target = RandomMatrix(Rows, OutputSize, 18);
            using var gradient = metric.CalculateGradient(output, target);
            var o = ToArray(output);
            var t = ToArray(target);
            var expected = new double[Rows * Members, OutputSize];
            for (var m = 0; m < Members; m++) {
                for (var i = 0; i < Rows; i++) {
                    for (var c = 0; c < OutputSize; c++)
                        expected[m * Rows + i, c] = t[i, c] - o[m * Rows + i, c];
                }
            }
            ShouldBe(gradient, expected);

            // the members' mean (n rows) goes to the inner metric as it is
            using var mean = RandomMatrix(Rows, OutputSize, 19);
            using var plain = metric.CalculateGradient(mean, target);
            using var inner = _factory.ErrorMetric.Quadratic.CalculateGradient(mean, target);
            plain.Segment.ToNewArray().Should().Equal(inner.Segment.ToNewArray());

            using var wrong = RandomMatrix(Rows * Members + 1, OutputSize, 20);
            var act = () => metric.CalculateGradient(wrong, target);
            act.Should().Throw<ArgumentException>();

            // a metric that is not this library's own is asked a member at a time: the same gradient, and it has seen every row
            var own = new SquaredError();
            using var asked = _factory.ErrorMetric.PerMember(own, Members).CalculateGradient(output, target);
            asked.Segment.ToNewArray().Should().Equal(gradient.Segment.ToNewArray());
            own.Rows.Should().Be(Rows * Members * OutputSize);
        }

        [Fact]
        public void ACheckpointOfAnotherMemberCountIsRefusedByTheMean()
        {
            var node = _factory.CreateEnsembleMean(3);
            var other = _factory.CreateEnsembleMean(2);
            var act = () => node.LoadParameters(_factory, other.SerialiseTo(null, null, null));
            act.Should().Throw<ArgumentException>();
            ((IEnsembleMean)node).Members.Should().Be(3);

            // six rows stay two rows of three members each
            using var x = RandomMatrix(6, 1, 41);
            using var mean = Execute(node, x);
            mean.RowCount.Should().Be(2);

            // the same count loads
            node.LoadParameters(_factory, _factory.CreateEnsembleMean(3).SerialiseTo(null, null, null));
            ((IEnsembleMean)node).Members.Should().Be(3);
        }

        // ---- piecewise linear embeddings -----------------------------------------------------------------------------------------

        const uint EmbeddingSize = 3;
        // column 1 is passed on; column 2 has a single bin
        static readonly float[]?[] Bins = [[-1f, -0.3f, 0.2f, 1f], null, [0f, 1f], [-2f, 0f, 0.5f, 0.75f, 2f]];

        /// <summary>The package's definition: a place in each bin, the first held at 1 from above, the last at 0 from below, those between both ways, a single bin not at all</summary>
        static double[,] Expected(double[,] x, IPiecewiseLinearEmbeddings embeddings)
        {
            var bins = embeddings.Bins;
            var d = (int)embeddings.EmbeddingSize;
            var linearWeight = embeddings.LinearWeight.Segment.ToNewArray();
            var linearBias = embeddings.LinearBias.Segment.ToNewArray();
            var binWeight = ToArray(embeddings.BinWeight);
            var n = x.GetLength(0);
            var ret = new double[n, embeddings.OutputSize];
            int output = 0, embedded = 0, firstBin = 0;
            for (var c = 0; c < bins.Length; c++) {
                if (bins[c] is not { } edges) {
                    for (var i = 0; i < n; i++)
                        ret[i, output] = x[i, c];
                    ++output;
                    continue;
                }
                var count = edges.Length - 1;
                for (var i = 0; i < n; i++) {
                    for (var q = 0; q < d; q++) {
                        var sum = x[i, c] * linearWeight[embedded * d + q] + linearBias[embedded * d + q];
                        for (var t = 0; t < count; t++) {
                            var place = (x[i, c] - edges[t]) / ((double)edges[t + 1] - edges[t]);
                            if (count > 1) {
                                if (t > 0)
                                    place = Math.Max(place, 0);
                                if (t < count - 1)
                                    place = Math.Min(place, 1);
                            }
                            sum += place * binWeight[firstBin + t, q];
                        }
                        ret[i, output + q] = sum;
                    }
                }
                output += d;
                ++embedded;
                firstBin += count;
            }
            return ret;
        }

        IMatrix<float> Columns(params float[][] columns)
        {
            return _lap.CreateMatrix((uint)columns[0].Length, (uint)columns.Length, (i, j) => columns[j][i]);
        }

        [Fact]
        public void EmbeddingsGiveTheValuesOfTheirFormula()
        {
            var node = _factory.CreatePiecewiseLinearEmbeddings(Bins, EmbeddingSize);
            var embeddings = (IPiecewiseLinearEmbeddings)node;
            embeddings.InputSize.Should().Be(4);
            embeddings.OutputSize.Should().Be(3 * EmbeddingSize + 1);
            embeddings.FeatureSizes.Should().Equal(EmbeddingSize, 1, EmbeddingSize, EmbeddingSize);
            embeddings.BinWeight.RowCount.Should().Be(3 + 1 + 4);
            embeddings.BinWeight.Segment.ToNewArray().Should().OnlyContain(v => v == 0f, "the bins' weights start as zeros: the embedding starts as a linear one");

            // below the first edge, on edges, inside bins, above the last edge
            using var x = Columns(
                [-1.4f, -1f, -0.7f, -0.3f, 0.1f, 0.2f, 1f, 1.3f],
                [5f, -4f, 3f, -2f, 1f, 0f, 0.5f, -0.5f],
                [-0.5f, 0f, 0.3f, 0.9f, 1f, 1.6f, 0.5f, 0.1f],
                [-2.6f, -2f, -1f, 0f, 0.25f, 0.6f, 0.75f, 2.7f]);

            // as made
            using (var fresh = Execute(node, x))
                ShouldBe(fresh, Expected(ToArray(x), embeddings));

            Fill(embeddings.LinearWeight, 21);
            Fill(embeddings.LinearBias, 22);
            Fill(embeddings.BinWeight, 23);
            var expected = Expected(ToArray(x), embeddings);
            var (output, backward, _) = Forward(node, x);
            ShouldBe(output, expected);
            backward.Dispose();
            output.Dispose();
            using var executed = Execute(node, x);
            ShouldBe(executed, expected);
        }

        [Fact]
        public void EmbeddingsErrorsAreTheSlopes()
        {
            var node = _factory.CreatePiecewiseLinearEmbeddings(Bins, EmbeddingSize);
            var embeddings = (IPiecewiseLinearEmbeddings)node;
            Fill(embeddings.LinearWeight, 24);
            Fill(embeddings.LinearBias, 25);
            Fill(embeddings.BinWeight, 26);

            // no value within a step of an edge: the embedding has a kink there
            using var x = Columns(
                [-1.4f, -0.7f, -0.05f, 0.6f, 1.3f, 0.45f],
                [5f, -4f, 3f, -2f, 1f, 0.5f],
                [-0.5f, 0.3f, 0.9f, 1.6f, 0.1f, 0.5f],
                [-2.6f, -1f, 0.25f, 0.6f, 1.2f, 2.7f]);
            ErrorsShouldBeTheSlopes(node, x, 27, embeddings.LinearWeight, embeddings.LinearBias, embeddings.BinWeight);
        }

        [Fact]
        public void ABinTooNarrowForFloatsGivesNumbers()
        {
            // a bin 1e-40 wide: a value of 1 lies 1e40 bin widths above it, more than a float holds. As made (the bin's weight 0)
            // the embedding is the linear part - 1 x 1 + 0 - and not infinity x 0
            var node = _factory.CreatePiecewiseLinearEmbeddings([[0f, 1e-40f]], 1);
            var embeddings = (IPiecewiseLinearEmbeddings)node;
            embeddings.LinearWeight.Segment[0] = 1f;
            embeddings.LinearBias.Segment[0] = 0f;
            using var x = Columns([1f, -1f, 0f, 5e-41f]);
            using (var executed = Execute(node, x))
                executed.Segment.ToNewArray().Should().Equal(1f, -1f, 0f, 5e-41f);

            // and every error of a backward pass is a number
            var (output, backward, context) = Forward(node, x);
            using var error = _lap.CreateMatrix(output.RowCount, output.ColumnCount, (_, _) => 0.5f);
            using var inputError = backward.Backward(error.AsGraphData(), context, [node]).ToList().Single().Signal.GetMatrix();
            inputError.Segment.ToNewArray().Should().OnlyContain(v => float.IsFinite(v));
            foreach (var e in ((MockLearningContext)context.LearningContext).Errors) {
                ((IMatrix<float>)e.Error).Segment.ToNewArray().Should().OnlyContain(v => float.IsFinite(v));
                e.Error.Dispose();
            }
            backward.Dispose();
            output.Dispose();

            // the place and its slope where floats run out: held at the largest float, the middle of the widest bin still a half
            PiecewiseLinearBins.Place(1f, 0f, 1e-40f).Should().Be(float.MaxValue);
            PiecewiseLinearBins.Place(-1f, 0f, 1e-40f).Should().Be(-float.MaxValue);
            PiecewiseLinearBins.Place(0f, -3e38f, 3e38f).Should().Be(0.5f);
            PiecewiseLinearBins.PerWidth(0f, 1e-40f).Should().Be(float.MaxValue);
            PiecewiseLinearBins.PerWidth(-3e38f, 3e38f).Should().BeGreaterThan(0f);
            float.IsNaN(PiecewiseLinearBins.Place(float.NaN, 0f, 1f)).Should().BeTrue();
            // an everyday bin: the float expression itself
            PiecewiseLinearBins.Place(0.3f, 0.1f, 0.7f).Should().Be((0.3f - 0.1f) / (0.7f - 0.1f));
            PiecewiseLinearBins.PerWidth(0.1f, 0.7f).Should().Be(1f / (0.7f - 0.1f));
        }

        [Fact]
        public void EmbeddingsRefuseBadBins()
        {
            var unsorted = () => _factory.CreatePiecewiseLinearEmbeddings([[0f, 1f, 1f]], 2);
            unsorted.Should().Throw<ArgumentException>();
            var oneEdge = () => _factory.CreatePiecewiseLinearEmbeddings([[0f]], 2);
            oneEdge.Should().Throw<ArgumentException>();
            var none = () => _factory.CreatePiecewiseLinearEmbeddings([null, null], 2);
            none.Should().Throw<ArgumentException>();
        }

        [Fact]
        public void BinsAreTheQuantilesOfTheValues()
        {
            // 0, 1 ... 100 in another order: four bins end at the quartiles
            var values = Enumerable.Range(0, 101).Select(i => (float)((i * 37) % 101)).ToArray();
            PiecewiseLinearBins.FromQuantiles(values, 4).Should().Equal(0f, 25f, 50f, 75f, 100f);
            // between two values: the quantile lies between them
            PiecewiseLinearBins.FromQuantiles([0f, 1f, 2f, 4f], 2).Should().Equal(0f, 1.5f, 4f);
            // quantiles that fall together count once; what is not a number is left out
            PiecewiseLinearBins.FromQuantiles([0f, 0f, 0f, 0f, 0f, 0f, 0f, 1f, 2f, float.NaN], 4).Should().Equal(0f, 2f);
            // fewer than two different numbers: no bins
            PiecewiseLinearBins.FromQuantiles([3f, 3f, 3f], 4).Should().BeNull();
            PiecewiseLinearBins.FromQuantiles([float.NaN, 1f], 4).Should().BeNull();
        }

        // ---- saving and loading --------------------------------------------------------------------------------------------------

        void ASavedNodeLoadsAsItWas(NodeBase node, IMatrix<float> x, params Func<NodeBase, IMatrix<float>>[] matrices)
        {
            var seed = 31;
            foreach (var matrix in matrices)
                Fill(matrix(node), seed++);
            var loaded = _factory.Create(node.SerialiseTo(null, null, null));
            loaded.Id.Should().Be(node.Id);
            PartsOf(loaded).Select(p => p.Id).Should().Equal(PartsOf(node).Select(p => p.Id));
            foreach (var matrix in matrices)
                matrix(loaded).Segment.ToNewArray().Should().Equal(matrix(node).Segment.ToNewArray());
            using var expected = Execute(node, x);
            using var actual = Execute(loaded, x);
            actual.Segment.ToNewArray().Should().Equal(expected.Segment.ToNewArray());

            // a checkpoint read into the existing node: its values, the node's own matrices
            var before = matrices.Select(matrix => matrix(node)).ToArray();
            foreach (var matrix in matrices)
                Fill(matrix(node), seed++);
            node.LoadParameters(_factory, loaded.SerialiseTo(null, null, null));
            for (var i = 0; i < matrices.Length; i++) {
                ReferenceEquals(matrices[i](node), before[i]).Should().BeTrue();
                matrices[i](node).Segment.ToNewArray().Should().Equal(matrices[i](loaded).Segment.ToNewArray());
            }
        }

        [Fact]
        public void SavedEnsembleNodesLoadAsTheyWere()
        {
            using var shared = RandomMatrix(Rows, InputSize, 28);
            using var members = RandomMatrix(Rows * Members, InputSize, 29);
            ASavedNodeLoadsAsItWas(_factory.CreateBatchEnsembleFeedForward(Members, InputSize, OutputSize, true, EnsembleScaling.RandomSigns, null, "first"), shared,
                n => ((IBatchEnsembleFeedForward)n).Weight, n => ((IBatchEnsembleFeedForward)n).InputScale, n => ((IBatchEnsembleFeedForward)n).OutputScale, n => ((IBatchEnsembleFeedForward)n).Bias);
            ASavedNodeLoadsAsItWas(_factory.CreateBatchEnsembleFeedForward(Members, InputSize, OutputSize, false), members,
                n => ((IBatchEnsembleFeedForward)n).Weight, n => ((IBatchEnsembleFeedForward)n).InputScale, n => ((IBatchEnsembleFeedForward)n).OutputScale, n => ((IBatchEnsembleFeedForward)n).Bias);
            ASavedNodeLoadsAsItWas(_factory.CreateEnsembleLinear(Members, InputSize, OutputSize), members,
                n => ((IEnsembleLinear)n).Weight, n => ((IEnsembleLinear)n).Bias);
            using var columns = RandomMatrix(Rows, 4, 30);
            ASavedNodeLoadsAsItWas(_factory.CreatePiecewiseLinearEmbeddings(Bins, EmbeddingSize), columns,
                n => ((IPiecewiseLinearEmbeddings)n).LinearWeight, n => ((IPiecewiseLinearEmbeddings)n).LinearBias, n => ((IPiecewiseLinearEmbeddings)n).BinWeight);

            var mean = _factory.Create(_factory.CreateEnsembleMean(Members).SerialiseTo(null, null, null));
            ((IEnsembleMean)mean).Members.Should().Be(Members);

            // a part's name follows its node's
            PartsOf(_factory.CreateBatchEnsembleFeedForward(Members, InputSize, OutputSize, true, EnsembleScaling.Ones, null, "first")).Select(p => p.Name)
                .Should().Equal("first_weight", "first_inputscale", "first_outputscale", "first_bias");
        }

        [Fact]
        public void ACheckpointOfOtherSizesIsRefusedAndChangesNothing()
        {
            var node = _factory.CreateBatchEnsembleFeedForward(Members, InputSize, OutputSize, true);
            var layer = (IBatchEnsembleFeedForward)node;
            var before = layer.Weight.Segment.ToNewArray();
            var other = _factory.CreateBatchEnsembleFeedForward(Members + 1, InputSize, OutputSize, true);
            var act = () => node.LoadParameters(_factory, other.SerialiseTo(null, null, null));
            act.Should().Throw<ArgumentException>();
            layer.Weight.Segment.ToNewArray().Should().Equal(before);

            var heads = _factory.CreateEnsembleLinear(Members, InputSize, OutputSize);
            var otherHeads = _factory.CreateEnsembleLinear(Members, InputSize + 1, OutputSize);
            var act2 = () => heads.LoadParameters(_factory, otherHeads.SerialiseTo(null, null, null));
            act2.Should().Throw<ArgumentException>();

            var embeddings = _factory.CreatePiecewiseLinearEmbeddings(Bins, EmbeddingSize);
            var otherEmbeddings = _factory.CreatePiecewiseLinearEmbeddings([[-1f, 0f, 1f], null, [0f, 1f], [-2f, 0f, 0.5f, 0.75f, 2f]], EmbeddingSize);
            var act3 = () => embeddings.LoadParameters(_factory, otherEmbeddings.SerialiseTo(null, null, null));
            act3.Should().Throw<ArgumentException>();
        }

        // ---- TabM trained by the engine ------------------------------------------------------------------------------------------

        /// <summary>Rows of four values between -1 and 1; the target needs a product, an absolute value and a step</summary>
        sealed class CurveSource : IDataSource
        {
            public const int BatchRows = 16, Width = 4;
            readonly LinearAlgebraProvider<float> _lap;
            readonly float[][] _rows;
            readonly float[] _targets;
            readonly uint[][] _batches;

            public CurveSource(LinearAlgebraProvider<float> lap, int batches, int seed)
            {
                _lap = lap;
                var random = new Random(seed);
                _rows = new float[batches * BatchRows][];
                _targets = new float[_rows.Length];
                _batches = new uint[batches][];
                for (var b = 0; b < batches; b++)
                    _batches[b] = Enumerable.Range(b * BatchRows, BatchRows).Select(i => (uint)i).ToArray();
                for (var i = 0; i < _rows.Length; i++) {
                    var row = _rows[i] = Enumerable.Range(0, Width).Select(_ => 2f * random.NextSingle() - 1f).ToArray();
                    _targets[i] = Math.Abs(row[0]) - 0.5f * row[1] * row[2] + (row[3] > 0.2f ? 0.7f : 0f);
                }
                var mean = _targets.Average();
                for (var i = 0; i < _targets.Length; i++)
                    _targets[i] -= mean;
            }

            public float[] Column(int column) => _rows.Select(row => row[column]).ToArray();
            public float[] Row(uint row) => _rows[row];
            public float Target(uint row) => _targets[row];
            public double TargetVariance => _targets.Average(t => (double)t * t);

            public uint InputSize => Width;
            public uint? OutputSize => 1;
            public uint RowCount => (uint)_rows.Length;
            public VectorisationModel? InputVectoriser => null;
            public VectorisationModel? OutputVectoriser => null;
            public uint[][] GetSequentialBatches() => _batches;
            public IDataSource CloneWith(IDataTable dataTable) => throw new NotSupportedException();

            public Task<MiniBatch> Get(uint[] rows)
            {
                var input = _lap.CreateMatrix((uint)rows.Length, Width, (i, j) => _rows[rows[i]][j]);
                var target = _lap.CreateMatrix((uint)rows.Length, 1, (i, _) => _targets[rows[i]]);
                return Task.FromResult(new MiniBatch(rows, this, input.AsGraphData(), target.AsGraphData()));
            }
        }

        /// <summary>The squared error, and its sum over an epoch's rows</summary>
        sealed class SquaredError : IErrorMetric
        {
            public double Sum;
            public long Rows;
            public bool DisplayAsPercentage => false;
            public float Compute(IReadOnlyVector<float> output, IReadOnlyVector<float> targetOutput) => 0;
            public float Compute(float[] output, float[] targetOutput) => 0;

            public IMatrix<float> CalculateGradient(IMatrix<float> output, IMatrix<float> targetOutput)
            {
                var ret = targetOutput.Subtract(output);
                foreach (var difference in ret.Segment.ToNewArray()) {
                    Sum += (double)difference * difference;
                    ++Rows;
                }
                return ret;
            }
        }

        /// <summary>The first layer's weight after three epochs on batches of 16 rows (the layer has 16 outputs), its shared input's way as given</summary>
        static async Task<float[]> FirstWeightTrained(bool skipInputError, ExecutionGraph.Node.Ensemble.BatchEnsembleFeedForward.SharedInputWay way)
        {
            var before = ExecutionGraph.Node.Ensemble.BatchEnsembleFeedForward.SharedInput;
            try {
                ExecutionGraph.Node.Ensemble.BatchEnsembleFeedForward.SharedInput = way;
                using var context = new BrightDataContext(null, 0);
                var graph = context.CreateGraphFactory();
                graph.CurrentPropertySet.Use(graph.GradientDescent.Adam);
                var source = new CurveSource(context.LinearAlgebraProvider, 8, 3);
                var engine = graph.CreateTrainingEngine(source, graph.ErrorMetric.PerMember(graph.ErrorMetric.Quadratic, 4), 0.01f, CurveSource.BatchRows + 1);
                var wire = graph.Connect(engine).AddTabM(4, [16, 16], 1, 0f, null, "tabm");
                wire.AddBackpropagation();
                using var executionContext = new GraphExecutionContext(engine) { SkipInputError = skipInputError };
                for (var epoch = 0; epoch < 3; epoch++)
                    await engine.Train(executionContext);
                return ((IBatchEnsembleFeedForward)wire.Find("tabm_1")!).Weight.Segment.ToNewArray();
            }
            finally {
                ExecutionGraph.Node.Ensemble.BatchEnsembleFeedForward.SharedInput = before;
            }
        }

        [Fact]
        public async Task TheFirstLayersWayFollowsTheRowsAndWhetherItsInputsErrorIsAskedFor()
        {
            // 16 rows a batch, 16 outputs. Not asked for its input's error (SkipInputError, nothing trained before it): as many rows
            // as outputs are enough for the members' weights side by side - bit for bit what that way gives when it is forced.
            // Asked for it, the same rows are under twice the outputs: the scaled rows, bit for bit
            const ExecutionGraph.Node.Ensemble.BatchEnsembleFeedForward.SharedInputWay byRows = ExecutionGraph.Node.Ensemble.BatchEnsembleFeedForward.SharedInputWay.ByRows,
                membersWeights = ExecutionGraph.Node.Ensemble.BatchEnsembleFeedForward.SharedInputWay.MembersWeights,
                scaledRows = ExecutionGraph.Node.Ensemble.BatchEnsembleFeedForward.SharedInputWay.ScaledRows;
            (await FirstWeightTrained(true, byRows)).Should().Equal(await FirstWeightTrained(true, membersWeights));
            (await FirstWeightTrained(false, byRows)).Should().Equal(await FirstWeightTrained(false, scaledRows));
            // the two ways are the same numbers to rounding, not to the bit: were they, the lines above would tell nothing apart
            (await FirstWeightTrained(true, membersWeights)).Should().NotEqual(await FirstWeightTrained(true, scaledRows));
        }

        [Fact]
        public async Task AnOutputActivationIsAppliedToEachMemberBeforeTheMean()
        {
            // classification: the executed graph must give the mean of the members' probabilities (what each member is trained to
            // give), not the sigmoid of the mean of their raw outputs
            const uint members = 3;
            using var context = new BrightDataContext(null, 0);
            var graph = context.CreateGraphFactory();
            var source = new CurveSource(context.LinearAlgebraProvider, 2, 5);
            var engine = graph.CreateTrainingEngine(source, graph.ErrorMetric.PerMember(graph.ErrorMetric.Quadratic, members), 0.01f, CurveSource.BatchRows + 1);
            var wire = graph.Connect(engine).AddTabM(members, [6], 1, 0f, null, "tabm", graph.SigmoidActivation());
            wire.AddBackpropagation();
            var block = (IBatchEnsembleFeedForward)wire.Find("tabm_1")!;
            var heads = (IEnsembleLinear)wire.Find("tabm_out")!;

            // members that disagree strongly
            Fill(heads.Weight, 51);
            heads.Weight.MultiplyInPlace(20f);
            Fill(heads.Bias, 52);

            var execution = graph.CreateExecutionEngine(engine.Graph);
            var apart = 0.0;
            long rows = 0;
            await foreach (var result in execution.Execute(source)) {
                var batchRows = result.MiniBatchSequence.MiniBatch.Rows;
                var n = batchRows.Length;
                var x = new double[n, CurveSource.Width];
                for (var i = 0; i < n; i++) {
                    for (var j = 0; j < CurveSource.Width; j++)
                        x[i, j] = source.Row(batchRows[i])[j];
                }
                var hidden = Expected(x, block);
                for (var i = 0; i < hidden.GetLength(0); i++) {
                    for (var c = 0; c < hidden.GetLength(1); c++)
                        hidden[i, c] = Math.Max(0, hidden[i, c]);
                }
                var raw = Expected(hidden, heads);
                result.Output.Length.Should().Be(n);
                for (var i = 0; i < n; i++) {
                    double meanProbability = 0, meanRaw = 0;
                    for (var m = 0; m < members; m++) {
                        meanProbability += 1.0 / (1.0 + Math.Exp(-raw[m * n + i, 0])) / members;
                        meanRaw += raw[m * n + i, 0] / members;
                    }
                    ((double)result.Output[i][0]).Should().BeApproximately(meanProbability, 1e-5);
                    apart = Math.Max(apart, Math.Abs(meanProbability - 1.0 / (1.0 + Math.Exp(-meanRaw))));
                    ++rows;
                }
            }
            rows.Should().Be(source.RowCount);
            apart.Should().BeGreaterThan(0.05, "the two ways of averaging must differ here, or this checks nothing");
        }

        // skipInputError: the first trained node is not asked for its input's error. A batch's 16 rows are then enough for the first
        // ensemble layer (16 outputs) to go over the members' weights side by side where it is the first trained node; asked for
        // the error (or after the embeddings) it takes the scaled rows - so the engine trains both ways here
        [Theory]
        [InlineData(false, false)]
        [InlineData(true, false)]
        [InlineData(false, true)]
        [InlineData(true, true)]
        public async Task TheEngineTrainsTabM(bool embeddings, bool skipInputError)
        {
            const uint members = 4;
            using var context = new BrightDataContext(null, 0);
            var graph = context.CreateGraphFactory();
            graph.CurrentPropertySet.Use(graph.GradientDescent.Adam);
            var source = new CurveSource(context.LinearAlgebraProvider, 40, 3);
            source.TargetVariance.Should().BeGreaterThan(0.15);
            var inner = new SquaredError();
            var engine = graph.CreateTrainingEngine(source, graph.ErrorMetric.PerMember(inner, members), 0.01f, CurveSource.BatchRows + 1);
            var wire = graph.Connect(engine);
            uint[]? featureSizes = null;
            if (embeddings) {
                var bins = Enumerable.Range(0, CurveSource.Width).Select(c => PiecewiseLinearBins.FromQuantiles(source.Column(c), 8)).ToArray();
                wire = wire.AddPiecewiseLinearEmbeddings(bins, 4, "embeddings");
                featureSizes = ((IPiecewiseLinearEmbeddings)wire.Find("embeddings")!).FeatureSizes;
            }
            wire.AddTabM(members, [16, 16], 1, 0f, featureSizes, "tabm").AddBackpropagation();
            var first = (IBatchEnsembleFeedForward)wire.Find("tabm_1")!;
            first.HasSharedInput.Should().BeTrue();
            ((IBatchEnsembleFeedForward)wire.Find("tabm_2")!).HasSharedInput.Should().BeFalse();
            var scalesBefore = first.InputScale.Segment.ToNewArray();

            using var executionContext = new GraphExecutionContext(engine) { SkipInputError = skipInputError };
            var loss = double.NaN;
            for (var epoch = 0; epoch < 120; epoch++) {
                inner.Sum = 0;
                inner.Rows = 0;
                await engine.Train(executionContext);
                inner.Rows.Should().Be(source.RowCount * members, "every member's rows meet the loss");
                loss = inner.Sum / inner.Rows;
            }
            // the mean loss of a member, far below what always answering the mean leaves
            loss.Should().BeLessThan(source.TargetVariance / 5);
            first.InputScale.Segment.ToNewArray().Should().NotEqual(scalesBefore, "the members' scales are trained");

            // executed: a row's prediction is the members' mean - one for each row of the batch - and as far below what always
            // answering the mean leaves (not held against the last epoch's loss: that is each batch's before its own update, and
            // at this level the last updates move the two apart by a quarter either way)
            var execution = graph.CreateExecutionEngine(engine.Graph);
            double sum = 0;
            long rows = 0;
            await foreach (var result in execution.Execute(source)) {
                result.Output.Length.Should().Be(CurveSource.BatchRows);
                var batchRows = result.MiniBatchSequence.MiniBatch.Rows;
                for (var i = 0; i < result.Output.Length; i++) {
                    result.Output[i].Size.Should().Be(1);
                    var difference = (double)result.Output[i][0] - source.Target(batchRows[i]);
                    sum += difference * difference;
                    ++rows;
                }
            }
            rows.Should().Be(source.RowCount);
            (sum / rows).Should().BeLessThan(source.TargetVariance / 5);
        }
    }
}
