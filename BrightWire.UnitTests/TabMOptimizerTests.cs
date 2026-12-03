using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using AwesomeAssertions;
using BrightData;
using BrightData.Buffer.Vectorisation;
using BrightData.LinearAlgebra;
using BrightWire.ExecutionGraph;
using BrightWire.ExecutionGraph.Engine.Helper;
using BrightWire.ExecutionGraph.GradientDescent;
using BrightWire.ExecutionGraph.Helper;
using BrightWire.ExecutionGraph.Node;
using BrightWire.ExecutionGraph.Node.Ensemble;
using Xunit;

namespace BrightWire.UnitTests
{
    public class TabMOptimizerTests
    {
        sealed class Source(LinearAlgebraProvider<float> lap) : IDataSource
        {
            readonly float[][] _rows = MakeRows();
            static float[][] MakeRows()
            {
                var random = new Random(12);
                return Enumerable.Range(0, 16).Select(_ => Enumerable.Range(0, 4).Select(_ => 2 * random.NextSingle() - 1).ToArray()).ToArray();
            }
            public uint InputSize => 4;
            public uint? OutputSize => 1;
            public uint RowCount => 16;
            public VectorisationModel? InputVectoriser => null;
            public VectorisationModel? OutputVectoriser => null;
            /// <summary>Hands a NaN in the first row's first column: a gradient that is not a number</summary>
            public bool Poison { get; set; }
            public uint[][] GetSequentialBatches() => [Enumerable.Range(0, 16).Select(i => (uint)i).ToArray()];
            public IDataSource CloneWith(IDataTable dataTable) => throw new NotSupportedException();
            public Task<MiniBatch> Get(uint[] rows)
            {
                var input = lap.CreateMatrix((uint)rows.Length, 4, (i, j) => Poison && i == 0 && j == 0 ? float.NaN : _rows[rows[i]][j]);
                var target = lap.CreateMatrix((uint)rows.Length, 1, (i, _) => 3 + _rows[rows[i]][0] - _rows[rows[i]][1] * _rows[rows[i]][2]);
                return Task.FromResult(new MiniBatch(rows, this, input.AsGraphData(), target.AsGraphData()));
            }
        }

        sealed class Run : IDisposable
        {
            public BrightDataContext Context { get; } = new(null, 0);
            public IGraphTrainingEngine Engine { get; }
            public TabMOptimizer Optimizer { get; }
            public GraphExecutionContext Execution { get; }
            public Source Data { get; }
            public List<string> Log { get; } = [];
            public Run(TabMOptimizerMode mode, bool embeddings = true, bool norm = true, float clip = 0f, TabMOptimizerOptions? options = null)
            {
                var graph = Context.CreateGraphFactory();
                graph.CurrentPropertySet.TemplateGradientDescentDescriptor = null;
                Data = new Source(Context.LinearAlgebraProvider);
                Engine = graph.CreateTrainingEngine(Data, graph.ErrorMetric.PerMember(graph.ErrorMetric.Quadratic, 3), 1f, 16);
                var wire = graph.Connect(Engine);
                uint[]? featureSizes = null;
                if (embeddings) {
                    wire.AddPiecewiseLinearEmbeddings(Enumerable.Range(0, 4).Select(_ => new[] { -1f, 0f, 1f }).ToArray(), 2, "embedding");
                    featureSizes = ((IPiecewiseLinearEmbeddings)wire.Find("embedding")!).FeatureSizes;
                }
                if (norm) wire.Add(graph.CreateLayerNormalisation(embeddings ? 8u : 4u, name: "norm"));
                wire.AddTabM(3, [6, 5], 1, 0f, featureSizes, "tabm").AddBackpropagation();
                Engine.LearningContext.GradientClippingNorm = clip;
                Optimizer = TabMOptimizer.Attach(Engine, (options ?? new()) with { Mode = mode, MuonLearningRate = 0.02f, AdamWLearningRate = 0.003f }, Log.Add);
                Execution = new GraphExecutionContext(Engine);
            }
            public Task Train(int seed = 41)
            {
                Context.ResetRandom(seed);
                return Engine.Train(Execution);
            }
            public TabMOptimizer.Checkpoint Snapshot()
            {
                using var stream = new MemoryStream();
                Optimizer.SaveCheckpoint(stream);
                stream.Position = 0;
                return JsonSerializer.Deserialize<TabMOptimizer.Checkpoint>(stream)!;
            }
            public void Dispose() { Execution.Dispose(); Context.Dispose(); }
        }

        [Fact]
        public void GroupsUseRolesAndCoverEveryParameterInStableOrder()
        {
            using var run = new Run(TabMOptimizerMode.Muon);
            var parameters = run.Optimizer.Parameters;
            parameters.Should().HaveCount(15);
            parameters.Sum(p => p.Count).Should().Be(252);
            parameters.Where(p => p.Group == "muon").Select(p => p.Name).Should().Equal("tabm_1.weight", "tabm_2.weight");
            parameters.Where(p => p.Group == "muon").Sum(p => p.Count).Should().Be(78);
            parameters.Select(p => p.Name).Should().Equal(parameters.Select(p => p.Name).Order(StringComparer.Ordinal));
            parameters.Select(p => p.Name).Distinct().Should().HaveCount(parameters.Count);
            parameters.Where(p => p.Role.Contains("Scale") || p.Role == "embedding" || p.Role == "normalization").Should().OnlyContain(p => p.Group == "adamw.no_decay");
            run.Log.Should().HaveCount(18); // 15 tensors and 3 group totals
            using var repeat = new Run(TabMOptimizerMode.Muon);
            repeat.Optimizer.Parameters.Should().Equal(parameters);
            using var adam = new Run(TabMOptimizerMode.AdamW);
            adam.Optimizer.Parameters.Should().OnlyContain(p => p.Group.StartsWith("adamw."));
        }

        [Theory]
        [InlineData(TabMOptimizerMode.AdamW)]
        [InlineData(TabMOptimizerMode.Muon)]
        public async Task TrainingStepIsFiniteAndUpdatesEveryParameterRole(TabMOptimizerMode mode)
        {
            using var run = new Run(mode, clip: 0.01f);
            var before = run.Snapshot();
            await run.Train();
            var after = run.Snapshot();
            run.Optimizer.CompletedSteps.Should().Be(1);
            run.Engine.LearningContext.ClippedBatchCount.Should().Be(1);
            foreach (var (a, b) in after.Parameters.Zip(before.Parameters)) {
                a.Step.Should().Be(1);
                a.Values.Should().OnlyContain(v => float.IsFinite(v));
                a.First.Should().OnlyContain(v => float.IsFinite(v));
                a.Second.Should().OnlyContain(v => float.IsFinite(v));
                a.Values.Should().NotEqual(b.Values, a.Parameter.Name);
            }
            var inference = run.Context.CreateGraphFactory().CreateExecutionEngine(run.Engine.Graph);
            await foreach (var result in inference.Execute(new Source(run.Context.LinearAlgebraProvider), 16)) {
                result.Output.Should().HaveCount(16); // one averaged output per row, not 3 member outputs
                result.Output.Should().OnlyContain(row => row.Size == 1 && float.IsFinite(row[0]));
            }
        }

        [Theory]
        [InlineData(TabMOptimizerMode.AdamW)]
        [InlineData(TabMOptimizerMode.Muon)]
        public async Task CheckpointRestoresNextUpdateAndScheduleExactly(TabMOptimizerMode mode)
        {
            using var original = new Run(mode, clip: 0.2f);
            original.Engine.LearningContext.ScheduleLearningRate(2, 0.5f);
            await original.Train();
            using var checkpoint = new MemoryStream();
            original.Optimizer.SaveCheckpoint(checkpoint);
            using var resumed = new Run(mode, clip: 0.2f);
            checkpoint.Position = 0;
            resumed.Optimizer.LoadCheckpoint(checkpoint);
            // Same epoch seed replays data order; the checkpoint deliberately does not pretend to serialize System.Random.
            await original.Train(42);
            await resumed.Train(42);
            original.Optimizer.LearningRateMultiplier.Should().Be(0.5f);
            JsonSerializer.Serialize(resumed.Snapshot()).Should().Be(JsonSerializer.Serialize(original.Snapshot()));
        }

        [Fact]
        public async Task ClippingReachesBothOptimizersAfterBackward()
        {
            using var free = new Run(TabMOptimizerMode.Muon, clip: 1e30f);
            await free.Train();
            var norm = free.Engine.LearningContext.LastGradientNorm;
            norm.Should().BeGreaterThan(0.1f);
            using var clipped = new Run(TabMOptimizerMode.Muon, clip: norm / 5);
            await clipped.Train();
            clipped.Engine.LearningContext.LastGradientNorm.Should().Be(norm);
            var factor = norm / 5 / (norm + 1e-6f);
            foreach (var (a, b) in free.Snapshot().Parameters.Zip(clipped.Snapshot().Parameters))
                for (var i = 0; i < a.First.Length; i++)
                    b.First[i].Should().BeApproximately(a.First[i] * factor, 2e-6f, a.Parameter.Name);
        }

        [Fact]
        public void NonFiniteGradientRejectsTheWholeStep()
        {
            using var run = new Run(TabMOptimizerMode.Muon);
            var before = JsonSerializer.Serialize(run.Snapshot());
            var layer = (BatchEnsembleFeedForward)run.Engine.Start.FindByName("tabm_1")!;
            var parts = layer.Parts.Cast<TrainedMatrix>().ToArray();
            foreach (var part in parts) {
                var gradient = part.Values.Clone();
                gradient.Segment.CopyFrom(Enumerable.Repeat(ReferenceEquals(part, parts[^1]) ? float.NaN : 1f, (int)gradient.Size).ToArray());
                run.Engine.LearningContext.AddError(NodeErrorType.Weight, part, gradient);
            }
            Action apply = run.Engine.LearningContext.ApplyUpdates;
            apply.Should().Throw<ArithmeticException>();
            JsonSerializer.Serialize(run.Snapshot()).Should().Be(before);
        }

        [Fact]
        public void EmptyMuonAndUnmappedTrainableNodesAreRejected()
        {
            using var context = new BrightDataContext(null, 0);
            var graph = context.CreateGraphFactory();
            var engine = graph.CreateTrainingEngine(new Source(context.LinearAlgebraProvider), graph.ErrorMetric.Quadratic, 1f, 16);
            graph.Connect(engine).AddTabM(3, [1], 1, name: "small").AddBackpropagation();
            Action attach = () => TabMOptimizer.Attach(engine, new() { Mode = TabMOptimizerMode.Muon }, _ => { });
            attach.Should().Throw<ArgumentException>().WithMessage("*No eligible*");
            // a layer derived from the feed forward layer (drop connect) is not a plain one: refused, not trained as one
            var unknown = graph.CreateTrainingEngine(new Source(context.LinearAlgebraProvider), graph.ErrorMetric.Quadratic, 1f, 16);
            graph.Connect(unknown).AddDropConnect(0.5f, 1).AddBackpropagation();
            Action attachUnknown = () => TabMOptimizer.Attach(unknown, new(), _ => { });
            attachUnknown.Should().Throw<NotSupportedException>().WithMessage("*parameter-role mapping*");
        }

        [Fact]
        public async Task IncompatibleCheckpointIsRejectedWithoutChangingWeights()
        {
            using var source = new Run(TabMOptimizerMode.Muon);
            await source.Train();
            using var stream = new MemoryStream();
            source.Optimizer.SaveCheckpoint(stream);
            using var target = new Run(TabMOptimizerMode.AdamW);
            var before = JsonSerializer.Serialize(target.Snapshot());
            stream.Position = 0;
            Action load = () => target.Optimizer.LoadCheckpoint(stream);
            load.Should().Throw<InvalidDataException>();
            JsonSerializer.Serialize(target.Snapshot()).Should().Be(before);
        }

        [Fact]
        public void NativeMuonMatchesReferenceVectorsIncludingOrientationAndMomentum()
        {
            using var context = new BrightDataContext(null, 0);
            using var matrix = context.LinearAlgebraProvider.CreateMatrix(2, 3, true);
            var momentum = new float[6];
            // the update as it is added (times the aspect scale), the momentum carried to the next step
            static float[] Update(IMatrix<float> parameter, float[] gradient, float[] momentum)
            {
                var next = new float[momentum.Length];
                using var update = NativeMuon.Orthogonalise(parameter, gradient, momentum, next, 0.95f, out var scale);
                next.CopyTo(momentum, 0);
                return update.Segment.ToNewArray().Select(v => v * scale).ToArray();
            }
            // Independent double-precision evaluation of pinned upstream equations, with BF16 cast omitted.
            // Logical PyTorch shape is 3x2; native shape is 2x3. These test both Newton-Schulz and sqrt(3/2).
            var first = Update(matrix, [1, 2, 3, 4, 5, 6], momentum);
            float[] expected = [-0.57259084f, 0.70235843f, 0.08871114f, 0.50147503f, 0.75001313f, 0.30059163f];
            for (var i = 0; i < 6; i++) first[i].Should().BeApproximately(expected[i], 3e-5f);
            var second = Update(matrix, [-1, 3, 2, -4, 1, 2], momentum);
            float[] expected2 = [-0.07412875f, 0.80068789f, 0.61256314f, -0.41842300f, 0.64321599f, 0.99975432f];
            for (var i = 0; i < 6; i++) second[i].Should().BeApproximately(expected2[i], 3e-5f);
            // a tall matrix is iterated on its own side (X^T X), upstream on its transpose: the same update
            using var tall = context.LinearAlgebraProvider.CreateMatrix(3, 2, true);
            var tallUpdate = Update(tall, [1, 2, 3, 4, 5, 6], new float[6]);
            float[] expectedTall = [-0.56829028f, 0.05774194f, 0.68377416f, 0.56335482f, 0.40561290f, 0.24787098f];
            for (var i = 0; i < 6; i++) tallUpdate[i].Should().BeApproximately(expectedTall[i], 3e-5f);
            Update(tall, new float[6], new float[6]).Should().Equal(new float[6]);
            // a gradient that is not a number is refused before anything is made of it
            FluentActions.Invoking(() => Update(tall, [1, 2, float.NaN, 4, 5, 6], new float[6])).Should().Throw<ArithmeticException>();
        }

        [Fact]
        public void TallAndWideIterationsAgreeOnLargerMatrices()
        {
            // a tall matrix's update against its transpose's (a wide one, upstream's own case), transposed back: the same
            using var context = new BrightDataContext(null, 0);
            var lap = context.LinearAlgebraProvider;
            var random = new Random(3);
            const uint rows = 37, columns = 11;
            var gradient = Enumerable.Range(0, (int)(rows * columns)).Select(_ => 2 * random.NextSingle() - 1).ToArray();
            using var tall = lap.CreateMatrix(rows, columns, true);
            using var wide = lap.CreateMatrix(columns, rows, true);
            using var tallGradient = lap.CreateMatrix(rows, columns, false);
            tallGradient.Segment.CopyFrom(gradient);
            using var wideGradient = tallGradient.Transpose();
            using var tallUpdate = NativeMuon.Orthogonalise(tall, gradient, new float[gradient.Length], new float[gradient.Length], 0.95f, out var tallScale);
            using var wideUpdate = NativeMuon.Orthogonalise(wide, wideGradient.Segment.ToNewArray(), new float[gradient.Length], new float[gradient.Length], 0.95f, out var wideScale);
            using var back = wideUpdate.Transpose();
            var a = tallUpdate.Segment.ToNewArray();
            var b = back.Segment.ToNewArray();
            for (var i = 0; i < a.Length; i++) a[i].Should().BeApproximately(b[i], 2e-5f);
            // inputs x outputs: 37 in, 11 out - no aspect correction; 11 in, 37 out - sqrt(37 / 11)
            tallScale.Should().Be(1f);
            wideScale.Should().BeApproximately(MathF.Sqrt(37f / 11f), 1e-6f);
        }

        [Fact]
        public async Task ARefusedStepLeavesTheEngineBetweenEpochsWithNothingChanged()
        {
            using var run = new Run(TabMOptimizerMode.Muon, embeddings: false, norm: false);
            await run.Train();
            var good = JsonSerializer.Serialize(run.Snapshot());
            using var saved = new MemoryStream();
            run.Optimizer.SaveCheckpoint(saved);

            // a NaN in the data: the epoch's step is refused, and the epoch broken off
            run.Data.Poison = true;
            Func<Task> poisoned = () => run.Train();
            await poisoned.Should().ThrowAsync<ArithmeticException>();
            run.Optimizer.CompletedSteps.Should().Be(1);
            // nothing was written, and the engine is between epochs: a checkpoint saves and loads
            JsonSerializer.Serialize(run.Snapshot()).Should().Be(good);
            saved.Position = 0;
            run.Optimizer.LoadCheckpoint(saved);

            // and it trains on
            run.Data.Poison = false;
            await run.Train();
            run.Optimizer.CompletedSteps.Should().Be(2);
            run.Snapshot().Parameters.Should().OnlyContain(p => p.Values.All(float.IsFinite));
        }

        [Theory]
        [InlineData(TabMOptimizerMode.AdamW)]
        [InlineData(TabMOptimizerMode.Muon)]
        public async Task PlainFeedForwardLayersAreTrainedWithTheOutputLayerOnAdamW(TabMOptimizerMode mode)
        {
            using var context = new BrightDataContext(null, 0);
            var graph = context.CreateGraphFactory();
            graph.CurrentPropertySet.TemplateGradientDescentDescriptor = null;
            var engine = graph.CreateTrainingEngine(new Source(context.LinearAlgebraProvider), graph.ErrorMetric.Quadratic, 1f, 16);
            graph.Connect(engine).AddFeedForward(6, "L1").Add(graph.ReluActivation()).AddFeedForward(5, "L2").Add(graph.ReluActivation()).AddFeedForward(1, "L3").AddBackpropagation();
            var options = new TabMOptimizerOptions { Mode = mode, AdamWLearningRate = 0.003f, AdamWWeightDecay = 0.01f };
            var optimizer = TabMOptimizer.Attach(engine, options, _ => { });

            var parameters = optimizer.Parameters.ToDictionary(p => p.Name);
            parameters.Keys.Should().Equal("L1.bias", "L1.weight", "L2.bias", "L2.weight", "L3.bias", "L3.weight");
            parameters["L1.weight"].Group.Should().Be(mode == TabMOptimizerMode.Muon ? "muon" : "adamw.decay");
            parameters["L2.weight"].Group.Should().Be(mode == TabMOptimizerMode.Muon ? "muon" : "adamw.decay");
            // the output layer is a head: AdamW in both modes
            parameters["L3.weight"].Should().Be(new TabMOptimizerParameter("L3.weight", "head.weight", "adamw.decay", 5, 1));
            parameters["L1.bias"].Should().Be(new TabMOptimizerParameter("L1.bias", "dense.bias", "adamw.no_decay", 1, 6));

            // a bias's error is the rows' error signal: its gradient is the columns' sums
            var lap = context.LinearAlgebraProvider;
            var layer = engine.Start.FindByName("L1")!;
            var error = lap.CreateMatrix(3, 6, (i, j) => 1f + i + 10 * j);
            engine.LearningContext.AddError(NodeErrorType.Bias, layer, error);
            engine.LearningContext.ApplyUpdates();
            var checkpoint = Snapshot(optimizer);
            var bias = checkpoint.Parameters.Single(p => p.Parameter.Name == "L1.bias");
            for (var j = 0; j < 6; j++)
                bias.First[j].Should().BeApproximately((1f - 0.9f) * (6f + 30 * j), 1e-5f);
            bias.Step.Should().Be(1);
            checkpoint.Parameters.Where(p => p.Parameter.Name != "L1.bias").Should().OnlyContain(p => p.Step == 0);

            // a training pass updates every parameter
            using var execution = new GraphExecutionContext(engine);
            await engine.Train(execution);
            optimizer.CompletedSteps.Should().Be(2);
            foreach (var (after, before) in Snapshot(optimizer).Parameters.Zip(checkpoint.Parameters)) {
                after.Values.Should().OnlyContain(v => float.IsFinite(v));
                after.Values.Should().NotEqual(before.Values, after.Parameter.Name);
            }
        }

        static TabMOptimizer.Checkpoint Snapshot(TabMOptimizer optimizer)
        {
            using var stream = new MemoryStream();
            optimizer.SaveCheckpoint(stream);
            stream.Position = 0;
            return JsonSerializer.Deserialize<TabMOptimizer.Checkpoint>(stream)!;
        }

        [Fact]
        public void TheVectorPathsGiveThePlainLoopsNumbers()
        {
            // lengths that leave values to the AVX2 pass and to the one-at-a-time tail after the AVX-512 pass
            var random = new Random(9);
            float[] Draw(int n, float low, float high) => Enumerable.Range(0, n).Select(_ => low + (high - low) * random.NextSingle()).ToArray();
            var step = new AdamWStep(0.9f, 0.95f, 0.19f, 0.0975f, 1e-10f, 0.99997f, 0.003f);
            foreach (var n in new[] { 0, 1, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32, 33, 47, 48, 49, 1000, 1007 }) {
                var gradient = Draw(n, -2f, 2f);
                var first = Draw(n, -1f, 1f);
                var second = Draw(n, 0f, 1f);
                var values = Draw(n, -1f, 1f);

                // AdamW: the moments and the values, as upstream's adam_update in floats
                var nextFirst = new float[n];
                var nextSecond = new float[n];
                OptimizerKernels.AdamWPrepare(gradient, first, second, values, nextFirst, nextSecond, step).Should().BeTrue();
                var m = gradient.Select((g, i) => 0.9f * first[i] + (1f - 0.9f) * g).ToArray();
                var s = gradient.Select((g, i) => 0.95f * second[i] + (1f - 0.95f) * (g * g)).ToArray();
                nextFirst.Should().Equal(m);
                nextSecond.Should().Equal(s);
                var updated = (float[])values.Clone();
                OptimizerKernels.AdamWCommit(updated, nextFirst, nextSecond, step);
                updated.Should().Equal(values.Select((v, i) => v * step.Keep + step.Rate * (m[i] / step.Correction1 / (MathF.Sqrt(s[i] / step.Correction2) + step.Epsilon))));

                // Muon: the momentum, the Nesterov blend and its sum of squares
                var momentum = new float[n];
                var blend = new float[n];
                var squares = OptimizerKernels.MuonMomentum(gradient, first, momentum, blend, 0.95f);
                var mu = gradient.Select((g, i) => 0.95f * first[i] + (1f - 0.95f) * g).ToArray();
                var u = gradient.Select((g, i) => (1f - 0.95f) * g + 0.95f * mu[i]).ToArray();
                momentum.Should().Equal(mu);
                blend.Should().Equal(u);
                squares.Should().BeApproximately(u.Sum(v => (double)v * v), 1e-9 * Math.Max(1, squares));

                // the step that adds an update, and its check
                var stepped = (float[])values.Clone();
                OptimizerKernels.StepIsFinite(values, gradient, 0.98f, 0.02f).Should().BeTrue();
                OptimizerKernels.Step(stepped, gradient, 0.98f, 0.02f);
                stepped.Should().Equal(values.Select((v, i) => v * 0.98f + 0.02f * gradient[i]));
                OptimizerKernels.AllFinite(values).Should().BeTrue();
            }

            // every pass finds a value that is not finite wherever it lies: in the AVX-512 pass, the AVX2 pass or the tail
            const int length = 1007;
            foreach (var position in new[] { 0, 15, 500, 991, 992, 999, 1000, 1006 }) {
                foreach (var bad in new[] { float.NaN, float.PositiveInfinity, float.NegativeInfinity }) {
                    var x = Draw(length, -1f, 1f);
                    x[position] = bad;
                    var clean = Draw(length, 0f, 1f);
                    OptimizerKernels.AllFinite(x).Should().BeFalse();
                    OptimizerKernels.AdamWPrepare(x, clean, clean, clean, new float[length], new float[length], step).Should().BeFalse();
                    OptimizerKernels.StepIsFinite(clean, x, 1f, 0.1f).Should().BeFalse();
                    double.IsFinite(OptimizerKernels.MuonMomentum(x, clean, new float[length], new float[length], 0.95f)).Should().BeFalse();
                }
            }

            // the columns' sums of a matrix stored column by column
            foreach (var rows in new[] { 1, 5, 16, 33, 100 }) {
                var matrix = Draw(rows * 7, -1f, 1f);
                var sums = new float[7];
                OptimizerKernels.ColumnSums(matrix, rows, sums);
                for (var c = 0; c < 7; c++)
                    sums[c].Should().BeApproximately(matrix.Skip(c * rows).Take(rows).Sum(), 1e-4f);
            }
        }

        [Fact]
        public void AdamWHasDecoupledDecayAndBiasCorrectionWhileBiasesHaveNoDecay()
        {
            using var run = new Run(TabMOptimizerMode.AdamW, options: new() { AdamWWeightDecay = 0.01f });
            var before = run.Snapshot();
            var block = (BatchEnsembleFeedForward)run.Engine.Start.FindByName("tabm_1")!;
            foreach (var part in block.Parts.Cast<TrainedMatrix>()) {
                var gradient = part.Values.Clone();
                gradient.Segment.CopyFrom(Enumerable.Repeat(1f, (int)gradient.Size).ToArray());
                run.Engine.LearningContext.AddError(NodeErrorType.Weight, part, gradient);
            }
            run.Engine.LearningContext.ApplyUpdates();
            foreach (var (a, b) in run.Snapshot().Parameters.Zip(before.Parameters)) {
                if (!a.Parameter.Name.StartsWith("tabm_1.")) {
                    a.Values.Should().Equal(b.Values);
                    a.Step.Should().Be(0);
                    continue;
                }
                var decay = a.Parameter.Group == "adamw.decay" ? 0.01f : 0f;
                for (var i = 0; i < a.Values.Length; i++)
                    a.Values[i].Should().BeApproximately(b.Values[i] * (1f - 0.003f * decay) + 0.003f / (1f + run.Optimizer.Options.AdamWEpsilon), 1e-7f);
            }
        }

        [Fact]
        public void DeferredBackwardRunsBeforeClippingAndFrozenPartsAreUntouched()
        {
            using var run = new Run(TabMOptimizerMode.Muon, clip: 0.001f);
            var block = (BatchEnsembleFeedForward)run.Engine.Start.FindByName("tabm_1")!;
            var part = block.Parts.Cast<TrainedMatrix>().First();
            var before = run.Snapshot();
            var callbackRan = false;
            run.Engine.LearningContext.DeferBackpropagation(null, _ => {
                callbackRan = true;
                var gradient = part.Values.Clone();
                gradient.Segment.CopyFrom(Enumerable.Repeat(1f, (int)gradient.Size).ToArray());
                run.Engine.LearningContext.AddError(NodeErrorType.Weight, part, gradient);
                return null;
            });
            run.Engine.LearningContext.ApplyUpdates();
            callbackRan.Should().BeTrue();
            run.Engine.LearningContext.ClippedBatchCount.Should().Be(1);
            run.Optimizer.CompletedSteps.Should().Be(1);
            run.Snapshot().Parameters.Single(p => p.Parameter.Name == "tabm_1.weight").Values.Should().NotEqual(before.Parameters.Single(p => p.Parameter.Name == "tabm_1.weight").Values);
            run.Engine.LearningContext.EnableNodeUpdates(block, false);
            var frozen = run.Snapshot();
            using var ignored = part.Values.Clone();
            run.Engine.LearningContext.AddError(NodeErrorType.Weight, part, ignored);
            run.Engine.LearningContext.ApplyUpdates();
            JsonSerializer.Serialize(run.Snapshot()).Should().Be(JsonSerializer.Serialize(frozen));
        }

        [Fact]
        public void DuplicateParameterNamesAreRejected()
        {
            using var context = new BrightDataContext(null, 0);
            var graph = context.CreateGraphFactory();
            var engine = graph.CreateTrainingEngine(new Source(context.LinearAlgebraProvider), graph.ErrorMetric.Quadratic, 1f, 16);
            graph.Connect(engine).AddBatchEnsembleFeedForward(3, 4, true, name: "duplicate")
                .AddBatchEnsembleFeedForward(3, 4, false, name: "duplicate").AddBackpropagation();
            Action attach = () => TabMOptimizer.Attach(engine, new(), _ => { });
            attach.Should().Throw<InvalidOperationException>().WithMessage("*Duplicate parameter registration*");
        }
    }
}
