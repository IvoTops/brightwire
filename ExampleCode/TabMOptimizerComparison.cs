using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Threading.Tasks;
using BrightData;
using BrightData.Buffer.Vectorisation;
using BrightData.LinearAlgebra;
using BrightWire;
using BrightWire.ExecutionGraph.Engine.Helper;
using BrightWire.ExecutionGraph.GradientDescent;
using BrightWire.ExecutionGraph.Helper;
using BrightWire.Helper;

namespace ExampleCode
{
    /// <summary>A bounded, reproducible pilot, not a claim about a production workload. No network downloads.</summary>
    internal static class TabMOptimizerComparison
    {
        const int SplitSeed = 20261202, TuneEpochs = 12, EvaluationEpochs = 30;
        const uint BatchSize = 64, Members = 4;
#if DEBUG
        const string BuildConfiguration = "Debug";
#else
        const string BuildConfiguration = "Release";
#endif
        sealed record Data(string Name, string Sha256, string[] Features, float[][] X, float[] Y, int[] Train, int[] Tune, int[] Validation);
        sealed record Result(TabMOptimizerOptions Options, int Seed, int Epochs, double Mse, double TrainingSeconds, double[] TrainingTimeSamples, string InitialWeightsSha256, long Steps, string SplitSha256,
            [property: JsonIgnore] IReadOnlyList<TabMOptimizerParameter> Parameters);

        sealed class Source(LinearAlgebraProvider<float> lap, Data data, int[] indices) : IDataSource
        {
            public uint InputSize => (uint)data.Features.Length;
            public uint? OutputSize => 1;
            public uint RowCount => (uint)indices.Length;
            public VectorisationModel? InputVectoriser => null;
            public VectorisationModel? OutputVectoriser => null;
            public uint[][] GetSequentialBatches() => [Enumerable.Range(0, indices.Length).Select(i => (uint)i).ToArray()];
            public IDataSource CloneWith(IDataTable table) => throw new NotSupportedException();
            public Task<MiniBatch> Get(uint[] rows)
            {
                var input = lap.CreateMatrix((uint)rows.Length, InputSize, (i, j) => data.X[indices[rows[i]]][j]);
                var target = lap.CreateMatrix((uint)rows.Length, 1, (i, _) => data.Y[indices[rows[i]]]);
                return Task.FromResult(new MiniBatch(rows, this, input.AsGraphData(), target.AsGraphData()));
            }
        }

        public static async Task Run(string[] args)
        {
            // Usage: tabm-optimizers [report.json] [house-price.dat]. Without a table, use the built-in synthetic curve.
            var output = Path.GetFullPath(args.Length > 0 ? args[0] : "tabm-optimizer-results.json");
            var data = await Load(args.Length > 1 ? args[1] : null);
            Console.WriteLine($"Dataset {data.Name}: train={data.Train.Length}, tuning={data.Tune.Length}, held-out validation={data.Validation.Length}, features={data.Features.Length}");
            // Equal trial budgets, different search spaces. Muon LR, auxiliary AdamW LR and both decays vary independently.
            // The pilot of 2026-12-02 ran with PyTorch's AdamW betas and epsilon (0.999, 1e-8), kept here so it reproduces; the
            // options' own defaults are upstream's auxiliary Adam (0.95, 1e-10)
            var pilot = new TabMOptimizerOptions { AdamWBeta2 = 0.999f, AdamWEpsilon = 1e-8f };
            var adam = (from lr in new[] { 0.0003f, 0.001f, 0.003f, 0.01f }
                        from wd in new[] { 0f, 0.001f, 0.01f, 0.1f }
                        select pilot with { Mode = TabMOptimizerMode.AdamW, AdamWLearningRate = lr, AdamWWeightDecay = wd }).ToArray();
            var muon = (from lr in new[] { 0.003f, 0.02f }
                        from aux in new[] { 0.001f, 0.003f }
                        from wd in new[] { 0f, 0.01f }
                        from auxWd in new[] { 0f, 0.01f }
                        select pilot with { Mode = TabMOptimizerMode.Muon, MuonLearningRate = lr, AdamWLearningRate = aux, MuonWeightDecay = wd, AdamWWeightDecay = auxWd }).ToArray();
            // Warm both code paths before timing. No warmup weights or data ordering are reused.
            await Train(data, adam[0], 101, 2, data.Tune);
            await Train(data, muon[0], 101, 2, data.Tune);
            var tuning = new List<Result>();
            for (var i = 0; i < adam.Length; i++) {
                // Alternate modes to reduce systematic machine-load/order effects.
                foreach (var option in i % 2 == 0 ? new[] { adam[i], muon[i] } : new[] { muon[i], adam[i] }) {
                    var result = await Train(data, option, 7, TuneEpochs, data.Tune);
                    tuning.Add(result);
                    Console.WriteLine($"Tune {tuning.Count}/32 {option.Mode}: MSE={result.Mse:F6}, train={result.TrainingSeconds:F3}s");
                }
            }
            var best = tuning.GroupBy(r => r.Options.Mode).Select(g => g.OrderBy(r => r.Mse).First().Options).OrderBy(o => o.Mode).ToArray();
            var rawEvaluation = new List<Result>();
            foreach (var seed in new[] { 7, 19, 43 }) {
                for (var repeat = 0; repeat < 5; repeat++) {
                    var order = repeat % 2 == 0 ? best : best.Reverse();
                    foreach (var option in order) {
                        var result = await Train(data, option, seed, EvaluationEpochs, data.Validation, seed == 7 && repeat == 0);
                        rawEvaluation.Add(result);
                        Console.WriteLine($"Evaluate {option.Mode} seed={seed} repeat={repeat + 1}: MSE={result.Mse:F6}, train={result.TrainingSeconds:F3}s");
                    }
                }
            }
            var evaluation = rawEvaluation.GroupBy(r => (r.Seed, r.Options.Mode)).Select(g => {
                if (g.Select(r => r.Mse).Distinct().Count() != 1) throw new InvalidOperationException("Repeated seeded runs differ");
                var samples = g.Select(r => r.TrainingSeconds).ToArray();
                return g.First() with { TrainingSeconds = samples.Order().ElementAt(samples.Length / 2), TrainingTimeSamples = samples };
            }).ToList();
            foreach (var pair in evaluation.GroupBy(r => r.Seed)) {
                if (pair.Select(r => r.InitialWeightsSha256).Distinct().Count() != 1 || pair.Select(r => r.SplitSha256).Distinct().Count() != 1)
                    throw new InvalidOperationException("Comparison did not use identical initial weights and splits");
            }
            var report = new {
                SchemaVersion = 1,
                UpstreamRevision = TabMOptimizer.UpstreamRevision,
                Runtime = RuntimeInformation.FrameworkDescription,
                OS = RuntimeInformation.OSDescription,
                Architecture = RuntimeInformation.ProcessArchitecture.ToString(),
                Provider = "managed FP32 CPU, MaxDegreeOfParallelism=1",
                Build = BuildConfiguration,
                TieredCompilation = Environment.GetEnvironmentVariable("DOTNET_TieredCompilation") ?? "runtime default",
                Dataset = data.Name, data.Sha256, data.Features,
                SplitSeed, TrainRows = data.Train.Length, TuningRows = data.Tune.Length, ValidationRows = data.Validation.Length,
                RowIndices = new { data.Train, data.Tune, data.Validation },
                Metric = "MSE in units standardized using the training target mean and standard deviation",
                Model = "TabM, 4 members, PLE 2 dimensions per feature with 8 quantile bins fit on training rows, hidden [16,16], dropout=0",
                ClippingNorm = 1f, BatchSize, TuneEpochs, EvaluationEpochs,
                Schedule = "Both independent rates multiplied by 0.3 after two thirds of the epochs; same schedule in both modes",
                Limitations = "Small fixed-split CPU pilot; 16 configurations per mode, one tuning seed and three evaluation seeds. Training times are per-seed medians of five identical reruns; all timing samples are retained. No production, CUDA, or mixed-precision claim. Timing excludes preprocessing, model construction and validation.",
                ParameterGroups = evaluation.GroupBy(r => r.Options.Mode).Select(g => new { Mode = g.Key.ToString(), Parameters = g.First().Parameters }),
                Selected = best,
                Tuning = tuning,
                Evaluation = evaluation,
                Summary = evaluation.GroupBy(r => r.Options.Mode).Select(g => new {
                    Mode = g.Key.ToString(), MeanValidationMse = g.Average(r => r.Mse),
                    StdValidationMse = Math.Sqrt(g.Sum(r => Math.Pow(r.Mse - g.Average(s => s.Mse), 2)) / (g.Count() - 1)),
                    MeanTrainingSeconds = g.Average(r => r.TrainingSeconds)
                }).ToArray()
            };
            await File.WriteAllTextAsync(output, JsonSerializer.Serialize(report, new JsonSerializerOptions { WriteIndented = true }));
            Console.WriteLine($"Report: {output}");
        }

        static async Task<Result> Train(Data data, TabMOptimizerOptions options, int seed, int epochs, int[] evaluation, bool log = false)
        {
            using var context = new BrightDataContext(null, seed);
            context.LinearAlgebraProvider.MaxDegreeOfParallelism = 1;
            var graph = context.CreateGraphFactory();
            // The attached optimiser owns its moments; avoid allocating unused legacy adaptive states.
            graph.CurrentPropertySet.TemplateGradientDescentDescriptor = null;
            var source = new Source(context.LinearAlgebraProvider, data, data.Train);
            var engine = graph.CreateTrainingEngine(source, graph.ErrorMetric.PerMember(graph.ErrorMetric.Quadratic, Members), 1f, BatchSize);
            var bins = Enumerable.Range(0, data.Features.Length).Select(c => PiecewiseLinearBins.FromQuantiles(data.Train.Select(i => data.X[i][c]).ToArray(), 8)).ToArray();
            var wire = graph.Connect(engine).AddPiecewiseLinearEmbeddings(bins, 2, "embedding");
            var sizes = ((IPiecewiseLinearEmbeddings)wire.Find("embedding")!).FeatureSizes;
            wire.AddTabM(Members, [16, 16], 1, 0f, sizes, "tabm").AddBackpropagation();
            engine.LearningContext.GradientClippingNorm = 1f;
            engine.LearningContext.ScheduleLearningRate((uint)(epochs * 2 / 3 + 1), 0.3f);
            var optimizer = TabMOptimizer.Attach(engine, options, log ? Console.WriteLine : _ => { });
            using var initial = new MemoryStream();
            optimizer.SaveCheckpoint(initial);
            initial.Position = 0;
            var state = JsonSerializer.Deserialize<TabMOptimizer.Checkpoint>(initial)!;
            var hash = Hash(JsonSerializer.Serialize(state.Parameters.Select(p => p.Values)));
            using var execution = new GraphExecutionContext(engine);
            var timer = Stopwatch.StartNew();
            for (var epoch = 0; epoch < epochs; epoch++) {
                context.ResetRandom(seed * 10000 + epoch); // stable data order, independent of optimiser and initialization draws
                await engine.Train(execution);
            }
            timer.Stop();
            var evaluator = graph.CreateExecutionEngine(engine.Graph);
            var test = new Source(context.LinearAlgebraProvider, data, evaluation);
            double squared = 0;
            long count = 0;
            await foreach (var result in evaluator.Execute(test, BatchSize)) {
                for (var row = 0; row < result.Output.Length; row++) {
                    var target = data.Y[evaluation[result.MiniBatchSequence.MiniBatch.Rows[row]]];
                    var difference = result.Output[row][0] - target;
                    squared += (double)difference * difference;
                    ++count;
                }
            }
            if (count != evaluation.Length || !double.IsFinite(squared)) throw new ArithmeticException("Invalid evaluation");
            return new(options, seed, epochs, squared / count, timer.Elapsed.TotalSeconds, [timer.Elapsed.TotalSeconds], hash, optimizer.CompletedSteps, Hash(JsonSerializer.Serialize(new[] { data.Train, data.Tune, evaluation })), optimizer.Parameters);
        }

        static string Hash(string value) => Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(value)));

        static async Task<Data> Load(string? path)
        {
            float[][] x;
            float[] y;
            string[] features;
            string name, sha;
            if (path == null) {
                name = "synthetic nonlinear regression (1024 rows)";
                var random = new Random(SplitSeed);
                x = Enumerable.Range(0, 1024).Select(_ => Enumerable.Range(0, 4).Select(_ => 2 * random.NextSingle() - 1).ToArray()).ToArray();
                y = x.Select(r => Math.Abs(r[0]) - 0.5f * r[1] * r[2] + (r[3] > 0.2f ? 0.7f : 0f)).ToArray();
                features = ["x0", "x1", "x2", "x3"];
                sha = Hash(JsonSerializer.Serialize(new { x, y }));
            }
            else {
                using var context = new BrightDataContext(null, SplitSeed);
                using var stream = File.OpenRead(path);
                sha = Convert.ToHexString(SHA256.HashData(stream));
                stream.Position = 0;
                using var table = await context.LoadTableFromStream(stream);
                var columns = table.GetColumnInfo().ToArray();
                var target = columns.Single(c => c.MetaData.GetName().Equals("price", StringComparison.OrdinalIgnoreCase) || c.MetaData.GetName().Equals("SalePrice", StringComparison.OrdinalIgnoreCase));
                var inputs = columns.Where(c => c.Index != target.Index && c.Type.IsNumeric() && !c.MetaData.GetName().Equals("id", StringComparison.OrdinalIgnoreCase)).ToArray();
                features = inputs.Select(c => c.MetaData.GetName()).ToArray();
                var values = new List<float[]>();
                foreach (var column in inputs) values.Add(await table.GetColumn<float>(column.Index).ToArray());
                y = await table.GetColumn<float>(target.Index).ToArray();
                x = Enumerable.Range(0, y.Length).Select(i => values.Select(v => v[i]).ToArray()).ToArray();
                name = Path.GetFileName(path) + " (deterministic sample of at most 1024 finite rows; numeric features, price target)";
            }
            var shuffle = new Random(SplitSeed);
            var all = Enumerable.Range(0, y.Length).Where(i => float.IsFinite(y[i]) && x[i].All(float.IsFinite)).ToArray();
            shuffle.Shuffle(all);
            all = all.Take(1024).ToArray();
            if (all.Length < 100) throw new ArgumentException("At least 100 finite rows are needed");
            var trainCount = all.Length * 5 / 8;
            var tuneCount = (all.Length - trainCount) / 2;
            var train = all.Take(trainCount).ToArray();
            var tune = all.Skip(trainCount).Take(tuneCount).ToArray();
            var validation = all.Skip(trainCount + tuneCount).ToArray();
            // Fit every preprocessing statistic on training rows only. Preserve original row indices in the report.
            for (var c = 0; c < features.Length; c++) {
                var mean = train.Average(i => (double)x[i][c]);
                var sd = Math.Max(1e-8, Math.Sqrt(train.Average(i => Math.Pow(x[i][c] - mean, 2))));
                foreach (var i in all) x[i][c] = (float)((x[i][c] - mean) / sd);
            }
            var targetMean = train.Average(i => (double)y[i]);
            var targetSd = Math.Max(1e-8, Math.Sqrt(train.Average(i => Math.Pow(y[i] - targetMean, 2))));
            foreach (var i in all) y[i] = (float)((y[i] - targetMean) / targetSd);
            return new(name, sha, features, x, y, train, tune, validation);
        }
    }
}
