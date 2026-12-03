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
using AwesomeAssertions;
using Xunit;

namespace BrightWire.UnitTests
{
    /// <summary>
    /// Gradient norm clipping (ILearningContext.GradientClippingNorm), as PyTorch's clip_grad_norm_: the length of a batch's whole
    /// gradient - every trained matrix of every node together, as the gradient of a row's mean - held to a limit, every update
    /// shortened by the same factor. Checked on plain gradient descent, where an update is the learning rate times the gradient, so
    /// the gradients can be read back from the weights
    /// </summary>
    public class GradientClippingTests
    {
        const int Rows = 16, Width = 4;
        const float LearningRate = 0.05f;

        /// <summary>One batch of rows with a target that is far from a fresh network's output, so the first gradient is long</summary>
        sealed class OneBatch(LinearAlgebraProvider<float> lap, int batches = 1, float targetScale = 1f) : IDataSource
        {
            readonly float[][] _rows = Rows(batches);
            static float[][] Rows(int batches)
            {
                var random = new Random(11);
                return Enumerable.Range(0, batches * GradientClippingTests.Rows).Select(_ => Enumerable.Range(0, Width).Select(_ => 2f * random.NextSingle() - 1f).ToArray()).ToArray();
            }
            float Target(uint row) => targetScale * (3f + 2f * _rows[row][0] - _rows[row][1] * _rows[row][2]);

            public uint InputSize => Width;
            public uint? OutputSize => 1;
            public uint RowCount => (uint)_rows.Length;
            public VectorisationModel? InputVectoriser => null;
            public VectorisationModel? OutputVectoriser => null;
            public uint[][] GetSequentialBatches() => Enumerable.Range(0, _rows.Length / GradientClippingTests.Rows).Select(b => Enumerable.Range(b * GradientClippingTests.Rows, GradientClippingTests.Rows).Select(i => (uint)i).ToArray()).ToArray();
            public IDataSource CloneWith(IDataTable dataTable) => throw new NotSupportedException();

            public Task<MiniBatch> Get(uint[] rows)
            {
                var input = lap.CreateMatrix((uint)rows.Length, Width, (i, j) => _rows[rows[i]][j]);
                var target = lap.CreateMatrix((uint)rows.Length, 1, (i, _) => Target(rows[i]));
                return Task.FromResult(new MiniBatch(rows, this, input.AsGraphData(), target.AsGraphData()));
            }
        }

        /// <summary>What a training run left: every trained matrix by name, the last batch's gradient length and the batches clipped in the last epoch</summary>
        sealed record Trained(Dictionary<string, float[]> Before, Dictionary<string, float[]> After, float Norm, uint Clipped)
        {
            public float[] Step(string name) => After[name].Zip(Before[name], (a, b) => a - b).ToArray();
        }

        /// <summary>A two-layer network (4 -> 6 -> 1) trained by plain gradient descent with the given limit (0 = none)</summary>
        static async Task<Trained> TrainFeedForward(float limit, int epochs = 1, int batches = 1, float targetScale = 1f)
        {
            using var context = new BrightDataContext(null, 0);
            var graph = context.CreateGraphFactory();
            // plain gradient descent: the factory's own default is an adaptive optimiser, whose steps barely change with the gradient's length
            graph.CurrentPropertySet.TemplateGradientDescentDescriptor = null;
            var source = new OneBatch(context.LinearAlgebraProvider, batches, targetScale);
            var engine = graph.CreateTrainingEngine(source, graph.ErrorMetric.Quadratic, LearningRate, Rows + 1);
            var wire = graph.Connect(engine).AddFeedForward(6, "first").Add(graph.ReluActivation()).AddFeedForward(1, "second");
            wire.AddBackpropagation();
            engine.LearningContext.GradientClippingNorm = limit;
            Dictionary<string, float[]> Read()
            {
                var ret = new Dictionary<string, float[]>();
                foreach (var name in new[] { "first", "second" }) {
                    var layer = (IFeedForward)wire.Find(name)!;
                    ret[name + ".weight"] = layer.Weight.Segment.ToNewArray();
                    ret[name + ".bias"] = layer.Bias.Segment.ToNewArray();
                }
                return ret;
            }
            var before = Read();
            using var executionContext = new GraphExecutionContext(engine);
            for (var epoch = 0; epoch < epochs; epoch++)
                await engine.Train(executionContext);
            return new Trained(before, Read(), engine.LearningContext.LastGradientNorm, engine.LearningContext.ClippedBatchCount);
        }

        /// <summary>TabM (3 members, 4 -> 5 -> 1) trained one batch by plain gradient descent with the given limit</summary>
        static async Task<Trained> TrainTabM(float limit)
        {
            const uint members = 3;
            using var context = new BrightDataContext(null, 0);
            var graph = context.CreateGraphFactory();
            // plain gradient descent: the factory's own default is an adaptive optimiser, whose steps barely change with the gradient's length
            graph.CurrentPropertySet.TemplateGradientDescentDescriptor = null;
            var source = new OneBatch(context.LinearAlgebraProvider);
            var engine = graph.CreateTrainingEngine(source, graph.ErrorMetric.PerMember(graph.ErrorMetric.Quadratic, members), LearningRate, Rows + 1);
            var wire = graph.Connect(engine).AddTabM(members, [5], 1, 0f, null, "tabm");
            wire.AddBackpropagation();
            engine.LearningContext.GradientClippingNorm = limit;
            Dictionary<string, float[]> Read()
            {
                var block = (IBatchEnsembleFeedForward)wire.Find("tabm_1")!;
                var heads = (IEnsembleLinear)wire.Find("tabm_out")!;
                return new Dictionary<string, float[]> {
                    ["block.weight"] = block.Weight.Segment.ToNewArray(),
                    ["block.inputScale"] = block.InputScale.Segment.ToNewArray(),
                    ["block.outputScale"] = block.OutputScale.Segment.ToNewArray(),
                    ["block.bias"] = block.Bias.Segment.ToNewArray(),
                    ["heads.weight"] = heads.Weight.Segment.ToNewArray(),
                    ["heads.bias"] = heads.Bias.Segment.ToNewArray()
                };
            }
            var before = Read();
            using var executionContext = new GraphExecutionContext(engine);
            await engine.Train(executionContext);
            return new Trained(before, Read(), engine.LearningContext.LastGradientNorm, engine.LearningContext.ClippedBatchCount);
        }

        [Fact]
        public async Task ALimitNeverReachedChangesNothing()
        {
            // three epochs of four batches: without a limit, and with one far above any gradient - the same weights to the bit
            var plain = await TrainFeedForward(0f, 3, 4);
            var limited = await TrainFeedForward(1e30f, 3, 4);
            foreach (var name in plain.After.Keys)
                limited.After[name].Should().Equal(plain.After[name], name);
            plain.Norm.Should().Be(0f, "nothing is measured without a limit");
            limited.Norm.Should().BeGreaterThan(0f);
            limited.Clipped.Should().Be(0);
        }

        [Fact]
        public async Task TheLengthIsOfAllGradientsTogetherAsARowsMean()
        {
            // plain gradient descent: a weight moves by rate x its gradient summed over the rows, a bias by rate x the rows' MEAN
            // (FeedForward.UpdateBias). The length the context measured = the root of all those gradients' squares over the rows
            var free = await TrainFeedForward(1e30f);
            double squares = 0;
            foreach (var name in free.After.Keys) {
                var scale = name.EndsWith(".bias") ? Rows / (double)LearningRate : 1.0 / LearningRate;
                squares += free.Step(name).Sum(step => step * scale * (step * scale));
            }
            var expected = Math.Sqrt(squares) / Rows;
            expected.Should().BeGreaterThan(0.5, "the target is far from a fresh network's output");
            ((double)free.Norm).Should().BeApproximately(expected, expected * 1e-4);
        }

        [Fact]
        public async Task AGradientOverTheLimitIsShortenedAsAWhole()
        {
            var free = await TrainFeedForward(1e30f);
            var limit = free.Norm / 4f;
            var clipped = await TrainFeedForward(limit);
            clipped.Clipped.Should().Be(1);
            clipped.Norm.Should().Be(free.Norm, "the length is the gradient's before it is shortened");
            // every weight and bias of both layers moved by the same share of its free step: limit / (length + 1e-6)
            var factor = limit / (free.Norm + 1e-6);
            factor.Should().BeApproximately(0.25, 1e-4);
            foreach (var name in free.After.Keys) {
                var freeStep = free.Step(name);
                var clippedStep = clipped.Step(name);
                freeStep.Any(step => Math.Abs(step) > 1e-4f).Should().BeTrue(name + " must move, or this checks nothing");
                for (var i = 0; i < freeStep.Length; i++)
                    ((double)clippedStep[i]).Should().BeApproximately(freeStep[i] * factor, Math.Abs(freeStep[i]) * 1e-3 + 1e-6, name + " " + i);
            }
        }

        [Fact]
        public async Task AGradientUnderTheLimitIsLeftAlone()
        {
            var free = await TrainFeedForward(1e30f);
            var loose = await TrainFeedForward(free.Norm * 1.01f);
            loose.Clipped.Should().Be(0);
            foreach (var name in free.After.Keys)
                loose.After[name].Should().Equal(free.After[name], name);
        }

        [Fact]
        public async Task AnEnsemblesPartsAreShortenedTogether()
        {
            // TabM's layers train several matrices each (the shared weight, the members' scales and biases, the heads): parts of
            // their nodes, each with its own error. All of them are one gradient
            var free = await TrainTabM(1e30f);
            free.Norm.Should().BeGreaterThan(0.5f);
            var limit = free.Norm / 5f;
            var clipped = await TrainTabM(limit);
            clipped.Clipped.Should().Be(1);
            var factor = limit / (free.Norm + 1e-6);
            // the length: plain gradient descent moves every part by rate x its gradient summed over the rows
            double squares = 0;
            foreach (var name in free.After.Keys)
                squares += free.Step(name).Sum(step => (double)step / LearningRate * (step / LearningRate));
            ((double)free.Norm).Should().BeApproximately(Math.Sqrt(squares) / Rows, free.Norm * 1e-3);
            var moved = 0;
            foreach (var name in free.After.Keys) {
                var freeStep = free.Step(name);
                var clippedStep = clipped.Step(name);
                if (freeStep.Any(step => Math.Abs(step) > 1e-4f))
                    ++moved;
                for (var i = 0; i < freeStep.Length; i++)
                    ((double)clippedStep[i]).Should().BeApproximately(freeStep[i] * factor, Math.Abs(freeStep[i]) * 1e-3 + 1e-6, name + " " + i);
            }
            moved.Should().Be(free.After.Count, "every part must move, or its share is not checked");
        }

        [Fact]
        public async Task TheClippedBatchesAreCountedAnEpoch()
        {
            // four batches an epoch with a limit under every gradient: four counted, and the count starts again with the next epoch
            var one = await TrainFeedForward(1e-3f, 1, 4);
            one.Clipped.Should().Be(4);
            var two = await TrainFeedForward(1e-3f, 2, 4);
            two.Clipped.Should().Be(4);
        }

        [Fact]
        public async Task AGradientPastFloatsSquaresIsStillClipped()
        {
            // targets of ~1e20: every gradient is finite, but its values' squares pass float's largest value. The length is measured
            // (with doubles), the step clipped to the limit and finite
            const float limit = 1f;
            var huge = await TrainFeedForward(limit, targetScale: 1e20f);
            float.IsFinite(huge.Norm).Should().BeTrue();
            huge.Norm.Should().BeGreaterThan(1e18f);
            huge.Clipped.Should().Be(1);
            double squares = 0;
            foreach (var name in huge.After.Keys) {
                var step = huge.Step(name);
                step.Should().OnlyContain(value => float.IsFinite(value), name);
                var scale = name.EndsWith(".bias") ? Rows / (double)LearningRate : 1.0 / LearningRate;
                squares += step.Sum(value => value * scale * (value * scale));
            }
            (Math.Sqrt(squares) / Rows).Should().BeApproximately(limit, limit * 1e-3, "the step is the gradient shortened to the limit");
        }

        /// <summary>The same rows in every batch: <paramref name="copies"/> of one row</summary>
        sealed class CopiedRow(LinearAlgebraProvider<float> lap, int copies) : IDataSource
        {
            static readonly float[] Row = [0.3f, -0.8f, 0.5f, 0.1f];
            public uint InputSize => Width;
            public uint? OutputSize => 1;
            public uint RowCount => (uint)copies;
            public VectorisationModel? InputVectoriser => null;
            public VectorisationModel? OutputVectoriser => null;
            public uint[][] GetSequentialBatches() => [Enumerable.Range(0, copies).Select(i => (uint)i).ToArray()];
            public IDataSource CloneWith(IDataTable dataTable) => throw new NotSupportedException();

            public Task<MiniBatch> Get(uint[] rows)
            {
                var input = lap.CreateMatrix((uint)rows.Length, Width, (_, j) => Row[j]);
                var target = lap.CreateMatrix((uint)rows.Length, 1, (_, _) => 3f);
                return Task.FromResult(new MiniBatch(rows, this, input.AsGraphData(), target.AsGraphData()));
            }
        }

        /// <summary>A layer normalisation between two frozen layers, one batch of <paramref name="copies"/> of one row: the gradient length and the batches clipped</summary>
        static async Task<(float Norm, uint Clipped)> TrainLayerNormalisation(int copies, float limit)
        {
            using var context = new BrightDataContext(null, 0);
            var graph = context.CreateGraphFactory();
            graph.CurrentPropertySet.TemplateGradientDescentDescriptor = null;
            var source = new CopiedRow(context.LinearAlgebraProvider, copies);
            var engine = graph.CreateTrainingEngine(source, graph.ErrorMetric.Quadratic, LearningRate, (uint)copies);
            var wire = graph.Connect(engine).AddFeedForward(5, "in").AddLayerNormalisation(name: "norm").AddFeedForward(1, "out");
            wire.AddBackpropagation();
            // only the normalisation's gain and bias are measured
            engine.LearningContext.EnableNodeUpdates(wire.Find("in")!, false);
            engine.LearningContext.EnableNodeUpdates(wire.Find("out")!, false);
            engine.LearningContext.GradientClippingNorm = limit;
            using var executionContext = new GraphExecutionContext(engine);
            await engine.Train(executionContext);
            return (engine.LearningContext.LastGradientNorm, engine.LearningContext.ClippedBatchCount);
        }

        [Fact]
        public async Task ALayerNormalisationsBiasIsMeasuredAsAMeanOnce()
        {
            // a row's mean gradient is that of the row alone however often it is repeated: the bias's error, already the rows' mean,
            // must not be divided by the rows again
            var one = await TrainLayerNormalisation(1, 1e30f);
            var many = await TrainLayerNormalisation(64, 1e30f);
            one.Norm.Should().BeGreaterThan(1e-3f);
            many.Norm.Should().BeApproximately(one.Norm, one.Norm * 1e-4f);

            // and the same decision on a limit just under it
            (await TrainLayerNormalisation(1, one.Norm * 0.99f)).Clipped.Should().Be(1);
            (await TrainLayerNormalisation(64, one.Norm * 0.99f)).Clipped.Should().Be(1);
        }
    }
}
