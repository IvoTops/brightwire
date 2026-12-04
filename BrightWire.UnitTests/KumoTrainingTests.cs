using System;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Threading.Tasks;
using BrightData;
using BrightData.Avx512;
using BrightData.Cuda;
using BrightData.UnitTests.Helper;
using BrightWire.Kumo;
using Xunit;

namespace BrightWire.UnitTests;

public class KumoTrainingTests
{
    static readonly float[][] ContextRows = [[0.5f,-1,1], [0,0,2], [-0.5f,1,float.NaN], [1,0,-1]];
    static readonly float[][] QueryRows = [[float.NaN,1,0], [0.25f,0,0.75f]];
    static readonly bool[] Categories = [false,true,false];

    public static IEnumerable<object[]> Providers()
    {
        yield return [Avx512LinearAlgebraProvider.IsSupported ? "AVX-512" : "CPU"];
        if (new CudaFactAttribute().Skip == null)
            yield return ["CUDA"];
    }

    public static IEnumerable<object[]> Checkpoints()
    {
        foreach (var provider in Providers()) {
            yield return [provider[0], true];
            yield return [provider[0], false];
        }
    }

    static void SetProvider(BrightDataContext context, string provider)
    {
        if (provider == "AVX-512") context.UseAvx512();
        if (provider == "CUDA") context.UseCuda(Path.Combine(AppContext.BaseDirectory, "cuda", "brightwire.ptx"));
    }

    [CudaFact]
    public void CachedCudaColumnGroupsMatchIndependentCpuPredictions()
    {
        const int features = 17;
        var random = new Random(2);
        var categories = Enumerable.Range(0, features).Select(c => c % 3 == 0).ToArray();
        float[] Row() => categories.Select(cat => random.Next(8) == 0 ? float.NaN :
            cat ? random.Next(4) : random.NextSingle() * 2 - 1).ToArray();
        float[][] context = [Row(), Row(), Row(), Row()];
        float[] labels = [-1f, 0.3f, 0.8f, -0.5f];
        var queries = Enumerable.Range(0, 1027).Select(_ => Row()).ToArray();
        int[] sample = [0, 1, 1023, 1024, 1026];

        using var cpu = new BrightDataContext(null, 0);
        if (Avx512LinearAlgebraProvider.IsSupported) cpu.UseAvx512();
        var reference = KumoTabularSmall.Create(cpu.LinearAlgebraProvider, classifier: false, seed: 1);
        var expected = reference.Forward(context, labels, sample.Select(i => queries[i]).ToArray(), categories);

        using var gpu = new BrightDataContext(null, 0);
        SetProvider(gpu, "CUDA");
        var model = KumoTabularSmall.Create(gpu.LinearAlgebraProvider, classifier: false, seed: 1);
        using var fit = model.PrepareContext(context, labels, categories);
        var actual = fit.Predict(queries);
        for (int i = 0; i < sample.Length; i++) {
            Assert.Equal(expected[i].Length, actual[sample[i]].Length);
            for (int j = 0; j < expected[i].Length; j++)
                Assert.InRange(Math.Abs(expected[i][j] - actual[sample[i]][j]), 0, 0.0002f);
        }
    }

    [CudaFact]
    public void GroupedTrainingMatchesPerColumnGradientsIncludingTheTail()
    {
        const int rows = 5, contextRows = 3, columns = 17, width = 8, inducingRows = 3;
        using var gpu = new BrightDataContext(null, 0);
        SetProvider(gpu, "CUDA");
        var weights = new KumoWeights(new Random(5));
        var induce = new KumoTransformerBlock(weights, width, 2, true);
        var broadcast = new KumoTransformerBlock(weights, width, 2, false);
        var inputs = weights.Read(rows * columns * width, 1);
        var points = weights.Read(inducingRows * width, 1);
        var delta = weights.Read(inputs.Length, 0.1f);
        var parameters = new Dictionary<float[], IMatrix<float>>();
        try {
            using var grouped = new KumoTape(gpu.LinearAlgebraProvider, parameters);
            using var single = new KumoTape(gpu.LinearAlgebraProvider, parameters);
            var expectedColumns = new KumoTensor[columns];
            var cells = single.Parameter(inputs, rows * columns, width);
            var shared = single.Parameter(points, inducingRows, width);
            for (int c = 0; c < columns; c++) {
                var column = single.Rows(cells, c, rows, columns);
                var summary = induce.Forward(single, shared, single.Rows(column, 0, contextRows));
                expectedColumns[c] = broadcast.Forward(single, column, summary);
            }
            var expected = single.Pack(rows, expectedColumns);
            var actual = grouped.TrainColumnGroups(grouped.Parameter(inputs, rows * columns, width),
                grouped.Parameter(points, inducingRows, width), rows, columns, contextRows, induce, broadcast);

            static void Compare(IMatrix<float> reference, IMatrix<float> result)
            {
                var a = reference.Segment.ToNewArray();
                var b = result.Segment.ToNewArray();
                Assert.Equal(a.Length, b.Length);
                for (int i = 0; i < a.Length; i++)
                    Assert.InRange(Math.Abs(b[i] - a[i]), 0, 0.0001f * (1f + Math.Abs(a[i])));
            }
            Compare(expected.Value, actual.Value);
            single.Backward(expected, delta);
            grouped.Backward(actual, delta);
            Assert.Equal(single.Leaves.Count, grouped.Leaves.Count);
            foreach (var (storage, leaf) in single.Leaves)
                Compare(leaf.Gradient!, grouped.Leaves[storage].Gradient!);
        }
        finally {
            foreach (var matrix in parameters.Values) matrix.Dispose();
        }
    }

    // One unclipped 1e-4 SGD update, independently calculated with torch.autograd on
    // NVIDIA structured-data-models 73a880d and the official v1.0.1 small weights.
    [KumoCheckpointTheory]
    [MemberData(nameof(Checkpoints))]
    public void FullFineTuningMatchesReferenceStep(string provider, bool classifier)
    {
        using var context = new BrightDataContext(null, 0);
        SetProvider(context, provider);
        var path = Path.Combine(Environment.GetEnvironmentVariable(KumoCheckpointTheoryAttribute.DirectoryVariable)!,
            classifier ? "classifier.pt" : "regressor.pt");
        var model = KumoTabularSmall.Load(context.LinearAlgebraProvider, path);
        using var trainer = model.CreateTrainer();
        float[] labels = classifier ? [0,2,1,1] : [-1,0.5f,1,-0.5f];
        float[] target = classifier ? [2,0] : [0.25f,-0.75f];
        var loss = trainer.TrainStep(ContextRows, labels, QueryRows, target, Categories, 0.0001f, 0);
        Assert.InRange(Math.Abs(loss - (classifier ? 1.33263421 : 0.15863712)), 0, 0.0002);
        var tuned = trainer.ExportModel();
        var output = tuned.Forward(ContextRows, labels, QueryRows, Categories);
        int[] columns = classifier ? [0,1,2] : [0,499,998];
        double[][] expected = classifier
            ? [[0.01820062,0.81085676,0.01956362], [0.25289738,0.46738032,0.36829787]]
            : [[-2.92347836,0.43433774,7.27393007], [-2.45674109,-0.03357477,3.61081076]];
        for (int r = 0; r < output.Length; r++)
            for (int c = 0; c < columns.Length; c++)
                Assert.InRange(Math.Abs(output[r][columns[c]] - expected[r][c]), 0, 0.0002);
        var next = trainer.TrainStep(ContextRows, labels, QueryRows, target, Categories, 0.0001f, 0);
        Assert.InRange(Math.Abs(next - (classifier ? 1.32432365 : 0.15808828)), 0, 0.0002);
    }

    [Theory]
    [MemberData(nameof(Providers))]
    public void ScratchTrainingDecreasesLossAndCheckpointResumes(string provider)
    {
        using var context = new BrightDataContext(null, 0);
        SetProvider(context, provider);
        var model = KumoTabularSmall.Create(context.LinearAlgebraProvider, classifier: true, seed: 39);
        using var trainer = model.CreateTrainer();
        float[] labels = [0,2,1,1], targets = [2,0];
        var initial = trainer.TrainStep(ContextRows, labels, QueryRows, targets, Categories);
        var checkpointPath = Path.Combine(Path.GetTempPath(), Guid.NewGuid() + ".bwkumo");
        try {
            trainer.ExportModel().Save(checkpointPath);
            var expected = trainer.TrainStep(ContextRows, labels, QueryRows, targets, Categories);
            Assert.True(expected < initial, $"Expected loss to decrease from {initial} to {expected}");
            var restored = KumoTabularSmall.Load(context.LinearAlgebraProvider, checkpointPath);
            using var resumed = restored.CreateTrainer();
            var loss = resumed.TrainStep(ContextRows, labels, QueryRows, targets, Categories);
            Assert.Equal(expected, loss, 5);
            using var untouched = model.CreateTrainer();
            Assert.Equal(initial, untouched.TrainStep(ContextRows, labels, QueryRows, targets, Categories), 5);
        }
        finally {
            File.Delete(checkpointPath);
        }
    }

    [KumoCheckpointTheory]
    [MemberData(nameof(Checkpoints))]
    public void GradientsMatchTorchAutogradAcrossTheEncoderAndHead(string provider, bool classifier)
    {
        using var context = new BrightDataContext(null, 0);
        SetProvider(context, provider);
        using var archive = ZipFile.OpenRead(Path.Combine(Environment.GetEnvironmentVariable(KumoCheckpointTheoryAttribute.DirectoryVariable)!,
            classifier ? "classifier.pt" : "regressor.pt"));
        var storage = new KumoWeights(archive, classifier);
        var model = new KumoTabularSmall(context.LinearAlgebraProvider, storage, classifier);
        var parameters = new Dictionary<float[], IMatrix<float>>();
        try {
            using var tape = new KumoTape(context.LinearAlgebraProvider, parameters);
            float[] labels = classifier ? [0,2,1,1] : [-1,0.5f,1,-0.5f];
            float[] targets = classifier ? [2,0] : [0.25f,-0.75f];
            var output = model.TrainingForward(tape, [..ContextRows, ..QueryRows], labels, Categories);
            var (_, gradient) = KumoTrainer.Loss(output, targets, labels, classifier);
            tape.Backward(output, gradient);
            // All storages except the fixed rotary frequencies participate in this episode.
            Assert.Equal(storage.Storages.Count - 1, tape.Leaves.Values.Count(x => x.Gradient != null));
            // Storage numbers are from the pinned PyTorch archive. Class label weights have strides (1,10).
            (int storageId, int offset, float expected)[] checks = classifier
                ? [(0,55,0.06928872f),(7,891,0.04108889f),(11,14990,-0.02476986f),
                   (83,15,-0.01468282f),(210,774537,-0.03341318f),(320,1,0.44928890f)]
                : [(0,58,0.22136150f),(7,106,0.04187591f),(11,1780,0.00400153f),
                   (83,25,-0.00232482f),(210,588431,-0.00590055f),(320,398,0.00060160f)];
            foreach (var (id, index, expected) in checks) {
                var grad = tape.Leaves[storage.Storages[id]].Gradient!;
                Assert.InRange(Math.Abs(grad.Segment[(uint)index] - expected), 0, 0.0001f);
            }
        }
        finally {
            foreach (var matrix in parameters.Values) matrix.Dispose();
        }
    }

    [Theory]
    [MemberData(nameof(Checkpoints))]
    public async Task TrainFromLabeledTables(string provider, bool classifier)
    {
        using var context = new BrightDataContext(null, 0);
        SetProvider(context, provider);
        var model = KumoTabularSmall.Create(context.LinearAlgebraProvider, classifier, seed: 39);
        using var trainer = model.CreateTrainer();

        async Task<IDataTable> Build(bool query, bool invalid = false)
        {
            var builder = context.CreateTableBuilder();
            builder.CreateColumn(BrightDataType.Float, "feature");
            builder.CreateColumn(classifier ? BrightDataType.String : BrightDataType.Double, "target").MetaData.SetTarget(true);
            builder.CreateColumn(BrightDataType.String, "group");
            for (int i = 0; i < (query ? 2 : 4); i++) {
                object target = classifier ? (invalid ? "new class" : i % 2 == 0 ? "A" : "B")
                    : invalid ? double.NaN : 30.0 + i + (query ? 0.25 : 0);
                builder.AddRow(i == 1 ? float.NaN : (float)i, target, query ? "unseen" : i % 2 == 0 ? "even" : "odd");
            }
            return await builder.BuildInMemory();
        }

        using var labeledContext = await Build(false);
        using var labeledQuery = await Build(true);
        using var invalidQuery = await Build(true, invalid: true);
        await Assert.ThrowsAsync<ArgumentException>(() => trainer.TrainStepAsync(labeledContext, invalidQuery));
        var initial = await trainer.TrainStepAsync(labeledContext, labeledQuery, seed: 42);
        var next = await trainer.TrainStepAsync(labeledContext, labeledQuery, seed: 42);
        Assert.True(next >= 0 && next < initial, $"Expected a decrease from {initial} to {next}");
    }

    [Theory]
    [MemberData(nameof(Providers))]
    public void QueryTilesAccumulateIntoTheSameContextGradient(string provider)
    {
        using var context = new BrightDataContext(null, 0);
        SetProvider(context, provider);
        const int queries = 1025, keys = 1024;
        var parameters = new Dictionary<float[], IMatrix<float>>();
        try {
            using var tape = new KumoTape(context.LinearAlgebraProvider, parameters);
            var q = tape.Constant(queries, 2, new float[queries * 2]);
            var k = tape.Constant(keys, 2, new float[keys * 2]);
            var values = Enumerable.Range(0, keys * 2).Select(i => (float)(i % keys)).ToArray();
            var v = tape.Parameter(values, keys, 2);
            var output = tape.Attention(q, k, v, 1);
            Assert.Equal(511.5f, output.Value.Segment[queries - 1], 3);
            tape.Backward(output, Enumerable.Repeat(1f, 2 * queries).ToArray());
            Assert.All(v.Gradient!.Segment.ToNewArray(), x => Assert.Equal(queries / (float)keys, x, 5));
        }
        finally {
            foreach (var matrix in parameters.Values) matrix.Dispose();
        }
    }
}
