using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.Intrinsics;
using System.Threading.Tasks;
using BrightData;
using BrightData.Avx512;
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
    /// The transformer nodes over the rows of a mini batch (GraphFactory.CreateLayerNormalisation, CreateMultiHeadSelfAttention,
    /// CreateTransformerEncoder): a forward pass against the formulas written out here in double precision, every error a backward
    /// pass hands out against the slope measured by moving the value a little either way, what a row's result depends on, saving
    /// and loading, and a small network that can only be right by looking across the rows, trained by the engine.
    /// </summary>
    public class TransformerTests : IDisposable
    {
        const uint Rows = 5, Size = 4, Heads = 2, HiddenSize = 6;
        readonly BrightDataContext _context = new(null, 0);
        readonly LinearAlgebraProvider<float> _lap;
        readonly GraphFactory _factory;

        public TransformerTests()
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

        // ---- the formulas, written out -----------------------------------------------------------------------------------------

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

        static double[,] Project(double[,] x, IFeedForward layer)
        {
            var w = ToArray(layer.Weight);
            var b = layer.Bias.Segment.ToNewArray();
            var rows = x.GetLength(0);
            var ret = new double[rows, w.GetLength(1)];
            for (var i = 0; i < rows; i++) {
                for (var o = 0; o < w.GetLength(1); o++) {
                    double sum = b[o];
                    for (var c = 0; c < w.GetLength(0); c++)
                        sum += x[i, c] * w[c, o];
                    ret[i, o] = sum;
                }
            }
            return ret;
        }

        static double[,] Normalise(double[,] x, ILayerNormalisation normalisation)
        {
            var gain = normalisation.Gain.Segment.ToNewArray();
            var bias = normalisation.Bias.Segment.ToNewArray();
            var rows = x.GetLength(0);
            var size = x.GetLength(1);
            var ret = new double[rows, size];
            for (var i = 0; i < rows; i++) {
                double mean = 0, variance = 0;
                for (var j = 0; j < size; j++)
                    mean += x[i, j] / size;
                for (var j = 0; j < size; j++)
                    variance += (x[i, j] - mean) * (x[i, j] - mean) / size;
                var deviation = Math.Sqrt(variance + normalisation.Epsilon);
                for (var j = 0; j < size; j++)
                    ret[i, j] = gain[j] * (x[i, j] - mean) / deviation + bias[j];
            }
            return ret;
        }

        static double[,] Attend(double[,] x, IMultiHeadSelfAttention attention, double[,]? memory = null)
        {
            memory ??= x;
            var keys = memory.GetLength(0);
            var rows = x.GetLength(0);
            var size = (int)attention.Size;
            var headSize = size / (int)attention.Heads;
            var v = Project(memory, attention.Value);
            var joined = new double[rows, size];
            if (attention.IsUniform) {
                for (var j = 0; j < size; j++) {
                    double mean = 0;
                    for (var i = 0; i < keys; i++)
                        mean += v[i, j] / keys;
                    for (var i = 0; i < rows; i++)
                        joined[i, j] = mean;
                }
            }
            else {
                var q = Project(x, attention.Query!);
                var k = Project(memory, attention.Key!);
                for (var h = 0; h < attention.Heads; h++) {
                    var from = h * headSize;
                    for (var i = 0; i < rows; i++) {
                        // row i's weights: the softmax of its query's products with every row's key
                        var weights = new double[keys];
                        double sum = 0;
                        for (var other = 0; other < keys; other++) {
                            double score = 0;
                            for (var c = 0; c < headSize; c++)
                                score += q[i, from + c] * k[other, from + c];
                            weights[other] = Math.Exp(score / Math.Sqrt(headSize));
                            sum += weights[other];
                        }
                        for (var c = 0; c < headSize; c++) {
                            double value = 0;
                            for (var other = 0; other < keys; other++)
                                value += weights[other] / sum * v[other, from + c];
                            joined[i, from + c] = value;
                        }
                    }
                }
            }
            return Project(joined, attention.Output);
        }

        [Fact]
        public void CrossAttentionMatchesRectangularReference()
        {
            using var attention = _factory.CreateCrossAttention(Size, Heads);
            using var queries = Random(21, 3);
            using var memory = Random(22, 7);
            using var output = attention.Attend(queries, memory);
            ShouldBe(output, Attend(ToArray(queries), attention, ToArray(memory)));
        }

        static double[,] Add(double[,] a, double[,] b)
        {
            var ret = (double[,])a.Clone();
            for (var i = 0; i < a.GetLength(0); i++) {
                for (var j = 0; j < a.GetLength(1); j++)
                    ret[i, j] += b[i, j];
            }
            return ret;
        }

        static double[,] Encode(double[,] x, ITransformerEncoder encoder)
        {
            var y = Add(x, Attend(Normalise(x, encoder.AttentionNormalisation), encoder.Attention));
            var hidden = Project(Normalise(y, encoder.FeedForwardNormalisation), encoder.Hidden);
            for (var i = 0; i < hidden.GetLength(0); i++) {
                for (var j = 0; j < hidden.GetLength(1); j++)
                    hidden[i, j] = Math.Max(0, hidden[i, j]);
            }
            return Add(y, Project(hidden, encoder.Output));
        }

        // ---- running a node ----------------------------------------------------------------------------------------------------

        IMatrix<float> Random(int seed, uint rows = Rows, uint columns = Size)
        {
            var random = new Random(seed);
            return _lap.CreateMatrix(rows, columns, (_, _) => 2f * random.NextSingle() - 1f);
        }

        /// <summary>Other values than a new node's (a gain of 1, a bias of 0, an output projection of zeros would hide mistakes)</summary>
        static void Fill(INumericSegment<float> segment, int seed)
        {
            var random = new Random(seed);
            for (uint i = 0; i < segment.Size; i++)
                segment[i] = 1.2f * random.NextSingle() - 0.6f;
        }

        static void Fill(IFeedForward? layer, int seed)
        {
            if (layer == null)
                return;
            Fill(layer.Weight.Segment, seed);
            Fill(layer.Bias.Segment, seed + 1);
        }

        static void Fill(ILayerNormalisation normalisation, int seed)
        {
            Fill(normalisation.Gain.Segment, seed);
            Fill(normalisation.Bias.Segment, seed + 1);
        }

        static void Fill(IMultiHeadSelfAttention attention, int seed)
        {
            Fill(attention.Query, seed);
            Fill(attention.Key, seed + 2);
            Fill(attention.Value, seed + 4);
            Fill(attention.Output, seed + 6);
        }

        static void Fill(ITransformerEncoder encoder, int seed)
        {
            Fill(encoder.AttentionNormalisation, seed);
            Fill(encoder.Attention, seed + 10);
            Fill(encoder.FeedForwardNormalisation, seed + 20);
            Fill(encoder.Hidden, seed + 30);
            Fill(encoder.Output, seed + 40);
        }

        /// <summary>A training pass's output (the caller's to dispose) and its backward step</summary>
        (IMatrix<float> Output, IBackpropagate Backward, TestingContext Context) Forward(NodeBase node, IMatrix<float> x)
        {
            var context = new TestingContext(_lap);
            node.Forward(x.AsGraphData(), context);
            var (history, backward) = context.Forward.Single();
            return (history.Data.GetMatrix(), backward, context);
        }

        /// <summary>What a node makes of x outside training (no learning context): nothing is kept for a backward pass</summary>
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
            public IGraphData[] Output2 => [];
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

        // ---- the errors of a backward pass against measured slopes -------------------------------------------------------------

        /// <summary>
        /// The loss the slopes are measured on: the sum of output x weight, so the error handed to the backward pass is the weights
        /// </summary>
        double Loss(NodeBase node, IMatrix<float> x, float[] weights)
        {
            var (output, backward, _) = Forward(node, x);
            var values = output.Segment.ToNewArray();
            backward.Dispose();
            output.Dispose();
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

        static double[] ErrorOf(MockLearningContext learningContext, object node, NodeErrorType type)
        {
            var found = learningContext.Errors.Where(e => ReferenceEquals(e.Node, node) && e.Type == type).ToList();
            found.Should().HaveCount(1);
            return Array.ConvertAll(((IMatrix<float>)found[0].Error).Segment.ToNewArray(), v => (double)v);
        }

        /// <summary>A feed forward layer's weight error is the slope itself; its bias error has a row for every row of the batch: the slope is a column's sum</summary>
        void LayerShouldMatch(NodeBase node, IMatrix<float> x, float[] weights, MockLearningContext learningContext, IFeedForward? layer, string what)
        {
            if (layer == null)
                return;
            SlopesShouldBe(node, x, weights, layer.Weight.Segment, ErrorOf(learningContext, layer, NodeErrorType.Weight), what + " weight");
            var rows = (int)x.RowCount;
            var perRow = ErrorOf(learningContext, layer, NodeErrorType.Bias);
            var bias = new double[layer.Bias.Segment.Size];
            for (var o = 0; o < bias.Length; o++) {
                for (var i = 0; i < rows; i++)
                    bias[o] += perRow[o * rows + i];
            }
            SlopesShouldBe(node, x, weights, layer.Bias.Segment, bias, what + " bias");
        }

        /// <summary>A normalisation's gain error is the slope; its bias error is the mean over the rows, as a feed forward layer's bias is updated with</summary>
        void NormalisationShouldMatch(NodeBase node, IMatrix<float> x, float[] weights, MockLearningContext learningContext, ILayerNormalisation normalisation, string what)
        {
            SlopesShouldBe(node, x, weights, normalisation.Gain.Segment, ErrorOf(learningContext, normalisation, NodeErrorType.Weight), what + " gain");
            var bias = ErrorOf(learningContext, normalisation, NodeErrorType.Bias).Select(v => v * x.RowCount).ToArray();
            SlopesShouldBe(node, x, weights, normalisation.Bias.Segment, bias, what + " bias");
        }

        void AttentionShouldMatch(NodeBase node, IMatrix<float> x, float[] weights, MockLearningContext learningContext, IMultiHeadSelfAttention attention, string what)
        {
            LayerShouldMatch(node, x, weights, learningContext, attention.Query, what + " query");
            LayerShouldMatch(node, x, weights, learningContext, attention.Key, what + " key");
            LayerShouldMatch(node, x, weights, learningContext, attention.Value, what + " value");
            LayerShouldMatch(node, x, weights, learningContext, attention.Output, what + " output");
        }

        /// <summary>Runs a pass with the weights as the output's error; returns the learning context holding every error handed out, after checking the input's</summary>
        MockLearningContext InputShouldMatch(NodeBase node, IMatrix<float> x, float[] weights)
        {
            var (output, backward, context) = Forward(node, x);
            using var error = _lap.CreateMatrix(output.RowCount, output.ColumnCount, false);
            error.Segment.CopyFrom(weights);
            var inputError = backward.Backward(error.AsGraphData(), context, [node]).ToList().Single().Signal.GetMatrix();
            ReferenceEquals(inputError, error).Should().BeFalse("the error of the input is a matrix of its own");
            error.Segment.ToNewArray().Should().Equal(weights, "the error handed in is only read");
            var errors = Array.ConvertAll(inputError.Segment.ToNewArray(), v => (double)v);
            SlopesShouldBe(node, x, weights, x.Segment, errors, "input");
            backward.Dispose();
            output.Dispose();
            return (MockLearningContext)context.LearningContext;
        }

        float[] Weights(int seed)
        {
            var random = new Random(seed);
            return Enumerable.Range(0, (int)(Rows * Size)).Select(_ => 2f * random.NextSingle() - 1f).ToArray();
        }

        // ---- layer normalisation -----------------------------------------------------------------------------------------------

        [Fact]
        public void LayerNormalisationGivesTheValuesOfItsFormula()
        {
            var node = _factory.CreateLayerNormalisation(Size);
            var normalisation = (ILayerNormalisation)node;
            using var x = Random(1);

            // as made: every row at mean 0 and deviation 1 (a little under: the epsilon, against the variance of four values)
            var (fresh, backward, _) = Forward(node, x);
            var values = ToArray(fresh);
            for (var i = 0; i < Rows; i++) {
                var row = Enumerable.Range(0, (int)Size).Select(j => values[i, j]).ToArray();
                row.Average().Should().BeApproximately(0, 1e-5);
                row.Select(v => v * v).Average().Should().BeInRange(0.98, 1.0);
            }
            backward.Dispose();
            fresh.Dispose();

            // with a gain and a bias, training and not
            Fill(normalisation, 11);
            var expected = Normalise(ToArray(x), normalisation);
            var (output, backward2, _) = Forward(node, x);
            ShouldBe(output, expected);
            backward2.Dispose();
            output.Dispose();
            using var executed = Execute(node, x);
            ShouldBe(executed, expected);
        }

        [Fact]
        public void LayerNormalisationHandsOutTheSlopes()
        {
            var node = _factory.CreateLayerNormalisation(Size);
            Fill((ILayerNormalisation)node, 12);
            using var x = Random(2);
            var weights = Weights(3);
            var learningContext = InputShouldMatch(node, x, weights);
            NormalisationShouldMatch(node, x, weights, learningContext, (ILayerNormalisation)node, "normalisation");
        }

        // ---- self-attention ----------------------------------------------------------------------------------------------------

        [Theory]
        [InlineData(1u, false)]
        [InlineData(2u, false)]
        [InlineData(2u, true)]
        public void SelfAttentionGivesTheValuesOfItsFormula(uint heads, bool uniform)
        {
            var node = _factory.CreateMultiHeadSelfAttention(Size, heads, uniform);
            var attention = (IMultiHeadSelfAttention)node;
            attention.Heads.Should().Be(heads);
            attention.IsUniform.Should().Be(uniform);
            (attention.Query == null).Should().Be(uniform);
            (attention.Key == null).Should().Be(uniform);
            Fill(attention, 21);
            using var x = Random(4);
            var expected = Attend(ToArray(x), attention);

            var (output, backward, _) = Forward(node, x);
            ShouldBe(output, expected);
            backward.Dispose();
            output.Dispose();
            using var executed = Execute(node, x);
            ShouldBe(executed, expected);
        }

        [Theory]
        [InlineData(1u, false)]
        [InlineData(2u, false)]
        [InlineData(2u, true)]
        public void SelfAttentionHandsOutTheSlopes(uint heads, bool uniform)
        {
            var node = _factory.CreateMultiHeadSelfAttention(Size, heads, uniform);
            var attention = (IMultiHeadSelfAttention)node;
            Fill(attention, 22);
            using var x = Random(5);
            var weights = Weights(6);
            var learningContext = InputShouldMatch(node, x, weights);
            AttentionShouldMatch(node, x, weights, learningContext, attention, "attention");
        }

        [Fact]
        public void TheSizeMustBeAMultipleOfTheHeads()
        {
            var create = () => _factory.CreateMultiHeadSelfAttention(Size, 3);
            create.Should().Throw<ArgumentException>();
        }

        // ---- the encoder block -------------------------------------------------------------------------------------------------

        [Theory]
        [InlineData(false)]
        [InlineData(true)]
        public void TheEncoderGivesTheValuesOfItsFormula(bool uniform)
        {
            var node = _factory.CreateTransformerEncoder(Size, Heads, HiddenSize, 0f, uniform);
            var encoder = (ITransformerEncoder)node;
            Fill(encoder, 31);
            using var x = Random(7);
            var expected = Encode(ToArray(x), encoder);

            var (output, backward, _) = Forward(node, x);
            ShouldBe(output, expected);
            backward.Dispose();
            output.Dispose();
            using var executed = Execute(node, x);
            ShouldBe(executed, expected);
        }

        [Theory]
        [InlineData(false)]
        [InlineData(true)]
        public void TheEncoderHandsOutTheSlopes(bool uniform)
        {
            var node = _factory.CreateTransformerEncoder(Size, Heads, HiddenSize, 0f, uniform);
            var encoder = (ITransformerEncoder)node;
            Fill(encoder, 32);
            using var x = Random(8);
            var weights = Weights(9);
            var learningContext = InputShouldMatch(node, x, weights);
            NormalisationShouldMatch(node, x, weights, learningContext, encoder.AttentionNormalisation, "first normalisation");
            AttentionShouldMatch(node, x, weights, learningContext, encoder.Attention, "attention");
            NormalisationShouldMatch(node, x, weights, learningContext, encoder.FeedForwardNormalisation, "second normalisation");
            LayerShouldMatch(node, x, weights, learningContext, encoder.Hidden, "hidden");
            LayerShouldMatch(node, x, weights, learningContext, encoder.Output, "output");
        }

        [Fact]
        public void AnEncoderWithZeroOutputStartsByPassingItsInputOn()
        {
            var node = _factory.CreateTransformerEncoder(Size, Heads, HiddenSize, 0.3f, false, true);
            using var x = Random(10);
            var expected = ToArray(x);

            // training (the drop out has nothing to drop) and not
            var (output, backward, _) = Forward(node, x);
            ShouldBe(output, expected, 0);
            backward.Dispose();
            output.Dispose();
            using var executed = Execute(node, x);
            ShouldBe(executed, expected, 0);

            // and it can learn: the two last layers get errors that are not all zero
            var (output2, backward2, context) = Forward(node, x);
            using var error = Random(11);
            backward2.Backward(error.AsGraphData(), context, [node]).ToList();
            var encoder = (ITransformerEncoder)node;
            var learningContext = (MockLearningContext)context.LearningContext;
            ErrorOf(learningContext, encoder.Output, NodeErrorType.Weight).Should().Contain(v => v != 0);
            ErrorOf(learningContext, encoder.Attention.Output, NodeErrorType.Weight).Should().Contain(v => v != 0);
            backward2.Dispose();
            output2.Dispose();
        }

        [Fact]
        public void ARowsResultDoesNotDependOnTheOrderOfTheRows()
        {
            var node = _factory.CreateTransformerEncoder(Size, Heads, HiddenSize);
            Fill((ITransformerEncoder)node, 33);
            using var x = Random(12);
            using var output = Execute(node, x);
            var straight = ToArray(output);

            // the rows the other way round: each row's result moves with it
            var values = ToArray(x);
            using var reversed = _lap.CreateMatrix(Rows, Size, (i, j) => (float)values[Rows - 1 - i, j]);
            using var reversedOutput = Execute(node, reversed);
            var expected = new double[Rows, Size];
            for (var i = 0; i < Rows; i++) {
                for (var j = 0; j < Size; j++)
                    expected[i, j] = straight[Rows - 1 - i, j];
            }
            ShouldBe(reversedOutput, expected, 1e-5);

            // and it does depend on the other rows: one value of one row changed (not the whole row by the same amount: the
            // normalisation would take that off again), another row's result changes
            using var changed = _lap.CreateMatrix(Rows, Size, (i, j) => i == 0 && j == 0 ? (float)values[i, j] + 1f : (float)values[i, j]);
            using var changedOutput = Execute(node, changed);
            var after = ToArray(changedOutput);
            Enumerable.Range(0, (int)Size).Should().Contain(j => Math.Abs(after[Rows - 1, j] - straight[Rows - 1, j]) > 1e-4);
        }

        [Fact]
        public void DropOutIsOnlyThereWhileTraining()
        {
            var node = _factory.CreateTransformerEncoder(Size, Heads, HiddenSize, 0.5f);
            var encoder = (ITransformerEncoder)node;
            encoder.DropOut.Should().Be(0.5f);
            Fill(encoder, 34);
            using var x = Random(13);
            var expected = Encode(ToArray(x), encoder);

            using var executed = Execute(node, x);
            ShouldBe(executed, expected);

            var (output, backward, _) = Forward(node, x);
            var training = ToArray(output);
            var differences = 0;
            for (var i = 0; i < Rows; i++) {
                for (var j = 0; j < Size; j++) {
                    if (Math.Abs(training[i, j] - expected[i, j]) > 1e-4)
                        ++differences;
                }
            }
            differences.Should().BeGreaterThan(0);
            backward.Dispose();
            output.Dispose();
        }

        [Theory]
        [InlineData(false)]
        [InlineData(true)]
        public void ASavedEncoderLoadsAsItWas(bool uniform)
        {
            var node = _factory.CreateTransformerEncoder(Size, Heads, HiddenSize, 0.25f, uniform, false, "block");
            Fill((ITransformerEncoder)node, 35);
            using var x = Random(14);
            using var before = Execute(node, x);

            var loaded = _factory.Create(node.SerialiseTo(null, null, null));
            loaded.Should().NotBeSameAs(node);
            PartsShouldMatch(node, loaded);
            var encoder = (ITransformerEncoder)loaded;
            encoder.Size.Should().Be(Size);
            encoder.DropOut.Should().Be(0.25f);
            encoder.Attention.Heads.Should().Be(Heads);
            encoder.Attention.IsUniform.Should().Be(uniform);
            using var after = Execute(loaded, x);
            after.Segment.ToNewArray().Should().Equal(before.Segment.ToNewArray());

            // what was loaded trains: a backward pass hands out its errors
            var (output, backward, context) = Forward(loaded, x);
            using var error = Random(15);
            backward.Backward(error.AsGraphData(), context, [loaded]).ToList();
            ((MockLearningContext)context.LearningContext).Errors.Should().NotBeEmpty();
            backward.Dispose();
            output.Dispose();
        }

        [Fact]
        public void TheOtherTwoNodesLoadAsTheyWere()
        {
            using var x = Random(16);
            foreach (var node in new[] { _factory.CreateLayerNormalisation(Size, 1e-3f, "normalisation"), _factory.CreateMultiHeadSelfAttention(Size, Heads, false, false, "attention") }) {
                if (node is ILayerNormalisation normalisation)
                    Fill(normalisation, 36);
                else
                    Fill((IMultiHeadSelfAttention)node, 37);
                using var before = Execute(node, x);
                var loaded = _factory.Create(node.SerialiseTo(null, null, null));
                PartsShouldMatch(node, loaded);
                using var after = Execute(loaded, x);
                after.Segment.ToNewArray().Should().Equal(before.Segment.ToNewArray());
            }
        }

        [Fact]
        public void HeadColumnsAreCopiedFromAndIntoStridedMatrices()
        {
            // a 2 x 4 matrix whose values are every second value of a segment of 16: no run of an array, a copy of the whole rest
            // of the source would not fit
            using var backing = _lap.CreateSegment(16, i => i);
            var strided = _lap.CreateMatrix(2, 4, new BrightData.LinearAlgebra.Segments.MutableTensorSegmentWrapper<float>(backing, 0, 2, 8));
            strided.Segment.ToNewArray().Should().Equal(0, 2, 4, 6, 8, 10, 12, 14);

            using var first = ExecutionGraph.Node.Transformer.TransformerMath.Columns(_lap, strided, 0, 2);
            first.Segment.ToNewArray().Should().Equal(0, 2, 4, 6);
            using var last = ExecutionGraph.Node.Transformer.TransformerMath.Columns(_lap, strided, 2, 2);
            last.Segment.ToNewArray().Should().Equal(8, 10, 12, 14);

            // and written into one: the second and third columns, nothing else
            using var values = _lap.CreateMatrix(2, 2, (i, j) => 100 + 10 * j + i);
            ExecutionGraph.Node.Transformer.TransformerMath.SetColumns(strided, 1, values);
            strided.Segment.ToNewArray().Should().Equal(0, 2, 100, 101, 110, 111, 12, 14);
            backing.ToNewArray().Should().Equal(0, 1, 2, 3, 100, 5, 101, 7, 110, 9, 111, 11, 12, 13, 14, 15);

            var tooMany = () => ExecutionGraph.Node.Transformer.TransformerMath.Columns(_lap, strided, 3, 2);
            tooMany.Should().Throw<ArgumentException>();
        }

        /// <summary>A node of one of the three kinds, of <paramref name="size"/> values a row, with values of its own</summary>
        NodeBase NodeOfKind(string kind, uint size, uint hiddenSize, int seed)
        {
            switch (kind) {
                case "normalisation": {
                    var node = _factory.CreateLayerNormalisation(size, 1e-3f, "node");
                    Fill((ILayerNormalisation)node, seed);
                    return node;
                }
                case "attention": {
                    var node = _factory.CreateMultiHeadSelfAttention(size, Heads, false, false, "node");
                    Fill((IMultiHeadSelfAttention)node, seed);
                    return node;
                }
                default: {
                    var node = _factory.CreateTransformerEncoder(size, Heads, hiddenSize, 0.1f, false, false, "node");
                    Fill((ITransformerEncoder)node, seed);
                    return node;
                }
            }
        }

        static uint SizeOf(NodeBase node) => node switch {
            ILayerNormalisation normalisation => normalisation.Size,
            IMultiHeadSelfAttention attention => attention.Size,
            _ => ((ITransformerEncoder)node).Size
        };

        [Theory]
        [InlineData("normalisation", 8u, 4u)]
        [InlineData("normalisation", 4u, 8u)]
        [InlineData("attention", 8u, 4u)]
        [InlineData("attention", 4u, 8u)]
        [InlineData("encoder", 8u, 4u)]
        [InlineData("encoder", 4u, 8u)]
        public void ACheckpointOfAnotherSizeIsRefusedAndChangesNothing(string kind, uint size, uint savedSize)
        {
            var node = NodeOfKind(kind, size, HiddenSize, 44);
            var before = node.SerialiseTo(null, null, null).Data;
            var parametersBefore = Parameters(node);
            var partsBefore = SelfAndParts(node).ToList();

            var saved = NodeOfKind(kind, savedSize, HiddenSize, 45);
            var load = () => node.LoadParameters(_factory, saved.SerialiseTo(null, null, null));
            load.Should().Throw<ArgumentException>();

            SizeOf(node).Should().Be(size);
            node.SerialiseTo(null, null, null).Data.Should().Equal(before, "a refused checkpoint leaves the node as it was");
            Parameters(node).Should().Equal(parametersBefore);
            SelfAndParts(node).Should().Equal(partsBefore, "the node keeps its own parts");

            // and it still takes a checkpoint that fits
            var fits = NodeOfKind(kind, size, HiddenSize, 46);
            node.LoadParameters(_factory, fits.SerialiseTo(null, null, null));
            Parameters(node).Should().Equal(Parameters(fits));
        }

        [Fact]
        public void AnEncoderCheckpointOfAnotherHiddenSizeIsRefusedAndChangesNothing()
        {
            var node = NodeOfKind("encoder", Size, HiddenSize, 47);
            var before = node.SerialiseTo(null, null, null).Data;
            var saved = NodeOfKind("encoder", Size, HiddenSize + 2, 48);
            var load = () => node.LoadParameters(_factory, saved.SerialiseTo(null, null, null));
            load.Should().Throw<ArgumentException>();
            node.SerialiseTo(null, null, null).Data.Should().Equal(before);
        }

        [Theory]
        [InlineData(true)]
        [InlineData(false)]
        public void ParametersOfTheOtherKindOfAttentionMakeANodeThatKind(bool savedUniform)
        {
            // LoadParameters reads a checkpoint into the existing node: afterwards it is what was saved, queries and keys included
            using var x = Random(17);
            var saved = _factory.CreateMultiHeadSelfAttention(Size, Heads, savedUniform, false, "attention");
            Fill((IMultiHeadSelfAttention)saved, 38);
            using var expected = Execute(saved, x);

            var node = _factory.CreateMultiHeadSelfAttention(Size, Heads, !savedUniform, false, "attention");
            var attention = (IMultiHeadSelfAttention)node;
            var oldQuery = attention.Query;
            node.LoadParameters(_factory, saved.SerialiseTo(null, null, null));
            attention.IsUniform.Should().Be(savedUniform);
            (attention.Query == null).Should().Be(savedUniform);
            (attention.Key == null).Should().Be(savedUniform);
            PartsOf(node).Should().HaveCount(savedUniform ? 2 : 4);
            PartsOf(node).Should().OnlyContain(p => p.Id.StartsWith(node.Id) && p.Output != null);
            if (oldQuery != null)
                oldQuery.Weight.Segment.IsValid.Should().BeFalse("the queries and keys it no longer has are disposed");
            using var actual = Execute(node, x);
            actual.Segment.ToNewArray().Should().Equal(expected.Segment.ToNewArray());

            // inside an encoder too
            var savedBlock = _factory.CreateTransformerEncoder(Size, Heads, HiddenSize, 0f, savedUniform);
            Fill((ITransformerEncoder)savedBlock, 39);
            using var expectedBlock = Execute(savedBlock, x);
            var block = _factory.CreateTransformerEncoder(Size, Heads, HiddenSize, 0f, !savedUniform);
            block.LoadParameters(_factory, savedBlock.SerialiseTo(null, null, null));
            ((ITransformerEncoder)block).Attention.IsUniform.Should().Be(savedUniform);
            (((ITransformerEncoder)block).Attention.Query == null).Should().Be(savedUniform);
            SelfAndParts(block).Should().HaveCount(savedUniform ? 8 : 10);
            using var actualBlock = Execute(block, x);
            actualBlock.Segment.ToNewArray().Should().Equal(expectedBlock.Segment.ToNewArray());
        }

        // ---- parts: their ids, freezing a node, CUDA ---------------------------------------------------------------------------

        static IEnumerable<NodeBase> PartsOf(NodeBase node) => node is ExecutionGraph.Node.INodeWithParts withParts ? withParts.Parts : [];

        static IEnumerable<NodeBase> SelfAndParts(NodeBase node) => PartsOf(node).SelectMany(SelfAndParts).Prepend(node);

        /// <summary>
        /// A loaded node and every part of it (the parts of its parts too) have the ids and names of the saved node's: the parts'
        /// follow from the node's, are set, differ from each other, and each part has its list of wires
        /// </summary>
        static void PartsShouldMatch(NodeBase original, NodeBase loaded)
        {
            var before = SelfAndParts(original).ToList();
            var after = SelfAndParts(loaded).ToList();
            after.Should().HaveCount(before.Count);
            if (original is ExecutionGraph.Node.INodeWithParts)
                after.Count.Should().BeGreaterThan(1);
            for (var i = 0; i < before.Count; i++) {
                after[i].Id.Should().NotBeNullOrEmpty();
                after[i].Id.Should().Be(before[i].Id);
                after[i].Id.Should().StartWith(loaded.Id);
                after[i].Name.Should().Be(before[i].Name);
                after[i].Output.Should().NotBeNull();
            }
            after.Select(n => n.Id).Should().OnlyHaveUniqueItems();
        }

        [Fact]
        public void APartsNameFollowsItsNodesName()
        {
            var named = _factory.CreateTransformerEncoder(Size, Heads, HiddenSize, 0f, false, false, "block");
            SelfAndParts(named).Select(n => n.Name).Should().Equal("block", "block_normalisation1", "block_attention", "block_attention_query",
                "block_attention_key", "block_attention_value", "block_attention_output", "block_normalisation2", "block_hidden", "block_output");
            var nameless = _factory.CreateTransformerEncoder(Size, Heads, HiddenSize);
            SelfAndParts(nameless).Should().OnlyContain(n => n.Name == null);
            PartsShouldMatch(nameless, _factory.Create(nameless.SerialiseTo(null, null, null)));
        }

        /// <summary>Every trained value of a node and its parts, in order</summary>
        static float[] Parameters(NodeBase node) => SelfAndParts(node).SelectMany(n => n switch {
            IFeedForward layer => layer.Weight.Segment.ToNewArray().Concat(layer.Bias.Segment.ToNewArray()),
            ILayerNormalisation normalisation => normalisation.Gain.Segment.ToNewArray().Concat(normalisation.Bias.Segment.ToNewArray()),
            _ => []
        }).ToArray();

        [Fact]
        public async Task AFrozenEncoderKeepsItsWeightsAndStillPassesItsErrorOn()
        {
            using var context = new BrightDataContext(null, 0);
            var graph = context.CreateGraphFactory();
            graph.CurrentPropertySet.Use(graph.GradientDescent.Adam).Use(graph.WeightInitialisation.Xavier);
            var source = new SetSource(context.LinearAlgebraProvider, 12, 8);
            var engine = graph.CreateTrainingEngine(source, new SquaredError(), 0.01f, SetSource.SetSize + 1);
            var wire = graph.Connect(engine).AddFeedForward(8, "in").Add(graph.TanhActivation()).AddTransformerEncoder(2, 16, 0f, false, false, "block").AddFeedForward(1, "out");
            wire.AddBackpropagation();
            var block = wire.Find("block")!;
            var input = wire.Find("in")!;
            var output = wire.Find("out")!;
            Parameters(block).Length.Should().BeGreaterThan(100);

            using var executionContext = new GraphExecutionContext(engine);
            engine.LearningContext.EnableNodeUpdates(block, false);
            var (blockBefore, inputBefore, outputBefore) = (Parameters(block), Parameters(input), Parameters(output));
            for (var epoch = 0; epoch < 3; epoch++)
                await engine.Train(executionContext);
            Parameters(block).Should().Equal(blockBefore, "no part of a frozen block changes");
            Parameters(output).Should().NotEqual(outputBefore);
            Parameters(input).Should().NotEqual(inputBefore, "the layer before the block still gets its error through the block");

            // and it trains again once updates are back on
            engine.LearningContext.EnableNodeUpdates(block, true);
            await engine.Train(executionContext);
            Parameters(block).Should().NotEqual(blockBefore);
        }

        [Fact]
        public async Task QueriesAndKeysLoadedIntoAFrozenBlockStayFrozen()
        {
            // a frozen block of uniform attention (no queries or keys), then a checkpoint with learned attention read into it: the
            // queries and keys it makes then are frozen with the block
            using var context = new BrightDataContext(null, 0);
            var graph = context.CreateGraphFactory();
            graph.CurrentPropertySet.Use(graph.GradientDescent.Adam).Use(graph.WeightInitialisation.Xavier);
            var source = new SetSource(context.LinearAlgebraProvider, 12, 9);
            var engine = graph.CreateTrainingEngine(source, new SquaredError(), 0.01f, SetSource.SetSize + 1);
            var wire = graph.Connect(engine).AddFeedForward(8, "in").Add(graph.TanhActivation()).AddTransformerEncoder(2, 16, 0f, true, false, "block").AddFeedForward(1, "out");
            wire.AddBackpropagation();
            var block = wire.Find("block")!;
            var input = wire.Find("in")!;
            var attention = ((ITransformerEncoder)block).Attention;
            attention.Query.Should().BeNull();

            using var executionContext = new GraphExecutionContext(engine);
            engine.LearningContext.EnableNodeUpdates(block, false);
            var learned = graph.CreateTransformerEncoder(8, 2, 16, 0f, false, false, "block");
            Fill((ITransformerEncoder)learned, 43);
            block.LoadParameters(graph, learned.SerialiseTo(null, null, null));
            attention.Query.Should().NotBeNull();
            attention.Key.Should().NotBeNull();

            var (blockBefore, inputBefore, queryBefore) = (Parameters(block), Parameters(input), Parameters((NodeBase)attention.Query!));
            for (var epoch = 0; epoch < 2; epoch++)
                await engine.Train(executionContext);
            Parameters(block).Should().Equal(blockBefore, "the queries and keys made by the load are frozen with the block");
            Parameters(input).Should().NotEqual(inputBefore, "the layer before the block still gets its error through it");

            engine.LearningContext.EnableNodeUpdates(block, true);
            await engine.Train(executionContext);
            Parameters((NodeBase)attention.Query!).Should().NotEqual(queryBefore, "they train once the block does");
        }

        /// <summary>A training pass of a node on a provider and its backward pass with <paramref name="error"/>: the output, the input's error and every error handed to the learning context</summary>
        static (float[] Output, float[] InputError, List<(NodeErrorType Type, string Id, float[] Error)> Errors) Pass(LinearAlgebraProvider<float> lap, NodeBase node, float[,] x, float[] error)
        {
            using var input = lap.CreateMatrix((uint)x.GetLength(0), (uint)x.GetLength(1), (i, j) => x[i, j]);
            var context = new TestingContext(lap);
            node.Forward(input.AsGraphData(), context);
            var (history, backward) = context.Forward.Single();
            using var output = history.Data.GetMatrix();
            using var outputError = lap.CreateMatrix(output.RowCount, output.ColumnCount, false);
            outputError.Segment.CopyFrom(error);
            using var inputError = backward.Backward(outputError.AsGraphData(), context, [node]).ToList().Single().Signal.GetMatrix();
            backward.Dispose();
            var errors = ((MockLearningContext)context.LearningContext).Errors.Select(e => (e.Type, e.Node.Id, e.Error.Segment.ToNewArray())).ToList();
            foreach (var e in ((MockLearningContext)context.LearningContext).Errors)
                e.Error.Dispose();
            return (output.Segment.ToNewArray(), inputError.Segment.ToNewArray(), errors);
        }

        static void ShouldBeClose(float[] actual, float[] expected, string what)
        {
            actual.Should().HaveCount(expected.Length, what);
            for (var i = 0; i < expected.Length; i++)
                actual[i].Should().BeApproximately(expected[i], 1e-4f * Math.Max(1f, Math.Abs(expected[i])), $"{what}, value {i}");
        }

        [BrightData.UnitTests.Helper.CudaFact]
        public void OnCudaTwoHeadsGiveTheValuesAndErrorsOfTheCpu()
        {
            using var cudaLap = new BrightData.Cuda.CudaLinearAlgebraProvider(_context, BrightData.Cuda.ExtensionMethods.CreateCudaProvider(_context, System.IO.Path.Combine(AppContext.BaseDirectory, "cuda", "brightwire.ptx")));
            var cudaFactory = new GraphFactory(cudaLap);
            cudaFactory.CurrentPropertySet.TemplateGradientDescentDescriptor = null;

            // 8 values a row in 2 heads: the second head's columns are written from column 4 on
            const uint size = 8, heads = 2;
            var random = new Random(31);
            var x = new float[7, size];
            for (var i = 0; i < x.GetLength(0); i++) {
                for (var j = 0; j < size; j++)
                    x[i, j] = 2f * random.NextSingle() - 1f;
            }
            var error = Enumerable.Range(0, x.Length).Select(_ => 2f * random.NextSingle() - 1f).ToArray();

            var attention = _factory.CreateMultiHeadSelfAttention(size, heads);
            Fill((IMultiHeadSelfAttention)attention, 41);
            var encoder = _factory.CreateTransformerEncoder(size, heads, 12);
            Fill((ITransformerEncoder)encoder, 42);
            foreach (var cpuNode in new[] { attention, encoder }) {
                // the same weights on the device: the node saved and loaded through the CUDA provider's factory
                using var cudaNode = cudaFactory.Create(cpuNode.SerialiseTo(null, null, null));
                var cpu = Pass(_lap, cpuNode, x, error);
                var cuda = Pass(cudaLap, cudaNode, x, error);
                ShouldBeClose(cuda.Output, cpu.Output, "output");
                ShouldBeClose(cuda.InputError, cpu.InputError, "input error");
                cuda.Errors.Select(e => (e.Type, e.Id)).Should().Equal(cpu.Errors.Select(e => (e.Type, e.Id)));
                for (var i = 0; i < cpu.Errors.Count; i++)
                    ShouldBeClose(cuda.Errors[i].Error, cpu.Errors[i].Error, $"{cpu.Errors[i].Type} error of {cpu.Errors[i].Id}");
            }
        }

        // ---- the arithmetic on vectors -----------------------------------------------------------------------------------------

        /// <summary>Runs with one of the kernels' paths, then back to the machine's own</summary>
        static void OnPath(ExecutionGraph.Node.Transformer.TransformerKernels.Kind kind, Action run)
        {
            ExecutionGraph.Node.Transformer.TransformerKernels.Path = kind;
            try {
                run();
            }
            finally {
                ExecutionGraph.Node.Transformer.TransformerKernels.Path = ExecutionGraph.Node.Transformer.TransformerKernels.Kind.Auto;
            }
        }

        static readonly ExecutionGraph.Node.Transformer.TransformerKernels.Kind[] Paths = [
            ExecutionGraph.Node.Transformer.TransformerKernels.Kind.Scalar, ExecutionGraph.Node.Transformer.TransformerKernels.Kind.Vector256,
            ExecutionGraph.Node.Transformer.TransformerKernels.Kind.Vector512, ExecutionGraph.Node.Transformer.TransformerKernels.Kind.Auto
        ];

        [Fact]
        public void TheVectorsExponentialIsRightToAFewPartsInTenMillion()
        {
            var values = new float[16];
            var results = new float[16];
            var random = new Random(41);
            double worst = 0;
            for (var round = 0; round < 4000; round++) {
                // softmax's own range (0 and below) and above it; the ends, where the result leaves a float's range, are held
                for (var k = 0; k < 16; k++)
                    values[k] = round % 2 == 0 ? -87f * random.NextSingle() : 170f * random.NextSingle() - 85f;
                ExecutionGraph.Node.Transformer.TransformerKernels.Exp(System.Runtime.Intrinsics.Vector512.Create<float>(values)).CopyTo(results);
                for (var k = 0; k < 16; k++)
                    worst = Math.Max(worst, Math.Abs(results[k] / Math.Exp(values[k]) - 1));
                ExecutionGraph.Node.Transformer.TransformerKernels.Exp(System.Runtime.Intrinsics.Vector256.Create<float>(values.AsSpan(0, 8))).CopyTo(results);
                for (var k = 0; k < 8; k++)
                    worst = Math.Max(worst, Math.Abs(results[k] / Math.Exp(values[k]) - 1));
            }
            worst.Should().BeLessThan(5e-7);

            // far out: finite, and 0 for all a softmax can tell
            ExecutionGraph.Node.Transformer.TransformerKernels.Exp(System.Runtime.Intrinsics.Vector512.Create(-1000f)).GetElement(0).Should().BeInRange(0f, 2e-38f);
            float.IsFinite(ExecutionGraph.Node.Transformer.TransformerKernels.Exp(System.Runtime.Intrinsics.Vector512.Create(1000f)).GetElement(0)).Should().BeTrue();
        }

        [Fact]
        public void TheSoftmaxIsTheSameOnEveryPath()
        {
            var random = new Random(42);
            // every short length (the values left over after whole vectors) and a day's
            foreach (var length in Enumerable.Range(1, 40).Append(649)) {
                var x = Enumerable.Range(0, length).Select(_ => 8f * random.NextSingle() - 4f).ToArray();
                var error = Enumerable.Range(0, length).Select(_ => 2f * random.NextSingle() - 1f).ToArray();
                const float scale = 0.35f;

                // written out in double precision
                var max = x.Max();
                var exponentials = x.Select(v => Math.Exp((v - max) * (double)scale)).ToArray();
                var expected = exponentials.Select(v => v / exponentials.Sum()).ToArray();
                var dot = expected.Zip(error, (p, e) => p * e).Sum();
                var expectedBack = expected.Zip(error, (p, e) => p * (e - dot) * scale).ToArray();

                foreach (var path in Paths) {
                    OnPath(path, () => {
                        // a guard either side: nothing is written beyond the values
                        var values = new float[length + 32];
                        Array.Fill(values, 777f);
                        x.CopyTo(values, 16);
                        ExecutionGraph.Node.Transformer.TransformerKernels.Softmax(values.AsSpan(16, length), scale);
                        values.Take(16).Concat(values.Skip(16 + length)).Should().OnlyContain(v => v == 777f);
                        for (var i = 0; i < length; i++)
                            ((double)values[16 + i]).Should().BeApproximately(expected[i], 2e-6, $"softmax, {path}, length {length}, value {i}");
                        values.Skip(16).Take(length).Sum(v => (double)v).Should().BeApproximately(1, 1e-5);

                        var back = new float[length + 32];
                        Array.Fill(back, 777f);
                        error.CopyTo(back, 16);
                        ExecutionGraph.Node.Transformer.TransformerKernels.SoftmaxBackward(values.AsSpan(16, length), back.AsSpan(16, length), scale);
                        back.Take(16).Concat(back.Skip(16 + length)).Should().OnlyContain(v => v == 777f);
                        for (var i = 0; i < length; i++)
                            ((double)back[16 + i]).Should().BeApproximately(expectedBack[i], 2e-6, $"backward, {path}, length {length}, value {i}");
                    });
                }
            }
        }

        [Fact]
        public void LayerNormalisationIsTheSameToTheBitOnEveryPath()
        {
            // 37 rows: whole vectors and values left over
            var node = _factory.CreateLayerNormalisation(Size);
            Fill((ILayerNormalisation)node, 43);
            using var x = Random(44, 37);
            using var error = Random(45, 37);
            float[]? firstOutput = null, firstInputError = null;
            foreach (var path in Paths) {
                OnPath(path, () => {
                    var (output, backward, context) = Forward(node, x);
                    var inputError = backward.Backward(error.AsGraphData(), context, [node]).ToList().Single().Signal.GetMatrix();
                    var outputValues = output.Segment.ToNewArray();
                    var inputErrorValues = inputError.Segment.ToNewArray();
                    firstOutput ??= outputValues;
                    firstInputError ??= inputErrorValues;
                    outputValues.Should().Equal(firstOutput, $"output, {path}");
                    inputErrorValues.Should().Equal(firstInputError, $"input error, {path}");
                    backward.Dispose();
                    output.Dispose();
                });
            }
        }

        [Theory]
        [InlineData(1)]   // TransformerKernels.Kind.Scalar
        [InlineData(2)]   // Vector256
        [InlineData(3)]   // Vector512
        public void TheEncoderHandsOutTheSlopesOnEveryPath(int path)
        {
            OnPath((ExecutionGraph.Node.Transformer.TransformerKernels.Kind)path, () => {
                TheEncoderGivesTheValuesOfItsFormula(false);
                TheEncoderHandsOutTheSlopes(false);
            });
        }

        // ---- trained by the engine ---------------------------------------------------------------------------------------------

        /// <summary>
        /// Sets of rows, a set a mini batch: a row's target is its first value less the mean of the set's first values - a network
        /// that looks at one row at a time cannot know that mean
        /// </summary>
        [Fact]
        public void NamedMemorySurvivesItsSourceBatchAndReleasesReplacedValues()
        {
            var source = new SetSource(_lap, 2, 8);
            var engine = _factory.CreateTrainingEngine(source, new SquaredError(), 0.01f, SetSource.SetSize + 1);
            using var memory = new GraphExecutionContext(engine);
            _lap.PushScope();
            INumericSegment<float> segment;
            try {
                var matrix = _lap.CreateMatrix(2, 2, (r, c) => 1 + r + c);
                segment = matrix.Segment;
                memory.SetMemory("a", matrix);
                memory.SetMemory("b", matrix);
            }
            finally { _lap.PopScope(); }

            using (var view = memory.GetMemory("a")) {
                using var replacement = _lap.CreateMatrix(1, 1, true);
                memory.SetMemory("a", replacement);
                memory.SetMemory("b", null);
                Assert.True(segment.IsValid);
                Assert.Equal(3f, view[1, 1]);
            }
            Assert.False(segment.IsValid);
        }

        sealed class ScopeCountingProvider(BrightDataContext context) : LinearAlgebraProvider<float>(context)
        {
            public int Depth => Scope.Count;
        }

        [Theory]
        [InlineData(true)]
        [InlineData(false)]
        public async Task StoppingPredictionEarlyReleasesBatchScopes(bool trainingEngine)
        {
            using var context = new BrightDataContext(null, 0);
            var lap = new ScopeCountingProvider(context);
            context.LinearAlgebraProvider = lap;
            var graph = context.CreateGraphFactory();
            var source = new SetSource(lap, 3, 8);
            var engine = graph.CreateTrainingEngine(source, new SquaredError(), 0.01f, SetSource.SetSize + 1);
            graph.Connect(engine).AddFeedForward(1, "out").AddBackpropagation();
            var results = trainingEngine
                ? ((ExecutionGraph.Engine.TrainingEngine)engine).Execute(source, SetSource.SetSize + 1)
                : graph.CreateExecutionEngine(engine.Graph).Execute(source, SetSource.SetSize + 1);

            int originalDepth = lap.Depth;
            await using (var iterator = results.GetAsyncEnumerator()) {
                Assert.True(await iterator.MoveNextAsync());
                Assert.True(lap.Depth > originalDepth);
            }
            Assert.Equal(originalDepth, lap.Depth);
        }

        sealed class SetSource : IDataSource
        {
            public const int SetSize = 6, Width = 3;
            readonly LinearAlgebraProvider<float> _lap;
            readonly float[][] _rows;
            readonly float[] _targets;
            readonly uint[][] _sets;

            public SetSource(LinearAlgebraProvider<float> lap, int sets, int seed)
            {
                _lap = lap;
                var random = new Random(seed);
                _rows = new float[sets * SetSize][];
                _targets = new float[sets * SetSize];
                _sets = new uint[sets][];
                for (var s = 0; s < sets; s++) {
                    _sets[s] = Enumerable.Range(s * SetSize, SetSize).Select(i => (uint)i).ToArray();
                    foreach (var i in _sets[s])
                        _rows[i] = Enumerable.Range(0, Width).Select(_ => 2f * random.NextSingle() - 1f).ToArray();
                    var mean = _sets[s].Average(i => _rows[i][0]);
                    foreach (var i in _sets[s])
                        _targets[i] = _rows[i][0] - mean;
                }
            }

            /// <summary>The mean squared target: what a network that always answers 0 is left with</summary>
            public double TargetVariance => _targets.Average(t => (double)t * t);

            public uint InputSize => Width;
            public uint? OutputSize => 1;
            public uint RowCount => (uint)_rows.Length;
            public VectorisationModel? InputVectoriser => null;
            public VectorisationModel? OutputVectoriser => null;
            public uint[][] GetSequentialBatches() => _sets;
            public IDataSource CloneWith(IDataTable dataTable) => throw new NotSupportedException();

            public Task<MiniBatch> Get(uint[] rows)
            {
                rows.Length.Should().Be(SetSize, "a mini batch is one whole set");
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

        async Task<double> TrainOnSets(bool withEncoder, bool uniform, bool useAvx512 = false)
        {
            using var context = new BrightDataContext(null, 0);
            if (useAvx512)
                context.UseAvx512();
            var graph = context.CreateGraphFactory();
            graph.CurrentPropertySet.Use(graph.GradientDescent.Adam).Use(graph.WeightInitialisation.Xavier);
            var source = new SetSource(context.LinearAlgebraProvider, 48, 7);
            source.TargetVariance.Should().BeGreaterThan(0.2);
            var metric = new SquaredError();
            var engine = graph.CreateTrainingEngine(source, metric, 0.01f, SetSource.SetSize + 1);
            var wire = graph.Connect(engine).AddFeedForward(8, "in").Add(graph.TanhActivation());
            if (withEncoder)
                wire = wire.AddTransformerEncoder(2, 16, 0f, uniform, true, "block");
            wire.AddFeedForward(1, "out").AddBackpropagation();

            using var executionContext = new GraphExecutionContext(engine);
            var loss = double.NaN;
            for (var epoch = 0; epoch < 150; epoch++) {
                metric.Sum = 0;
                metric.Rows = 0;
                await engine.Train(executionContext);
                metric.Rows.Should().Be(source.RowCount);
                loss = metric.Sum / metric.Rows;
            }
            return loss;
        }

        [BrightData.UnitTests.Helper.Avx512Fact]
        public async Task TheAvx512EngineTrainsAnEncoderToLookAcrossTheRows()
            => await VerifyEncoderTraining(true);

        [Fact]
        public async Task TheEngineTrainsAnEncoderToLookAcrossTheRows()
            => await VerifyEncoderTraining(false);

        async Task VerifyEncoderTraining(bool useAvx512)
        {
            // a row at a time: the set's mean stays unknown - a sixth of a value's variance (1 / 3) at SetSize 6, less what is known
            // of it from the row's own value
            var alone = await TrainOnSets(false, false, useAvx512);
            alone.Should().BeGreaterThan(0.03);

            // with the block the rows see each other: the error falls far below that - with attention, and with its uniform kind
            // (the mean of the rows is all this target needs)
            var attending = await TrainOnSets(true, false, useAvx512);
            attending.Should().BeLessThan(alone / 4);
            var uniform = await TrainOnSets(true, true, useAvx512);
            uniform.Should().BeLessThan(alone / 4);
        }
    }
}
