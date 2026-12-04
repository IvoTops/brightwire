using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using BrightData;
using BrightData.Avx512;
using BrightWire.Kumo;
using Xunit;

namespace BrightWire.UnitTests;

public sealed class KumoCheckpointTheoryAttribute : TheoryAttribute
{
    internal const string DirectoryVariable = "BRIGHTWIRE_KUMO_SMALL";
    public KumoCheckpointTheoryAttribute()
    {
        if (string.IsNullOrEmpty(Environment.GetEnvironmentVariable(DirectoryVariable)))
            Skip = $"Set {DirectoryVariable} to the directory containing the official small checkpoints.";
    }
}

public class KumoTabularTests
{
    public static IEnumerable<object[]> CheckpointProviders()
    {
        foreach (bool classifier in new[] { true, false }) {
            yield return [classifier, false];
            if (Avx512LinearAlgebraProvider.IsSupported)
                yield return [classifier, true];
        }
    }

    [Theory]
    [InlineData(0, -6.42224320, -0.25315794, 7.11616215)]
    [InlineData(1, -7.06441462, -0.10667410, 6.37379301)]
    [InlineData(2, -2.68328157, 0.14269545, 2.93340724)]
    [InlineData(3, -1.46523379, -0.04477618, 1.46523379)]
    public void ScalersMatchReferenceWithTiesMissingValuesAndUnseenExtremes(int method, double low, double mid, double high)
    {
        double[] input = [-2, 0, 1, 1, 3, 5, 8, double.NaN, -20, 1.5, 50];
        var result = KumoScaling.Transform(input, 8, method);
        Assert.True(double.IsNaN(result[7]));
        Assert.Equal(low, result[8], 5);
        Assert.Equal(mid, result[9], 5);
        Assert.Equal(high, result[10], 5);
    }

    [KumoCheckpointTheory]
    [MemberData(nameof(CheckpointProviders))]
    public async Task PredictFromLabeledTable(bool classify, bool useAvx512)
    {
        using var context = new BrightDataContext(null, 0);
        if (useAvx512)
            context.UseAvx512();
        var builder = context.CreateTableBuilder();
        builder.CreateColumn(BrightDataType.Float, "feature");
        builder.CreateColumn(classify ? BrightDataType.String : BrightDataType.Double, "target").MetaData.SetTarget(true);
        builder.CreateColumn(BrightDataType.String, "group");
        for (int i = 0; i < 12; i++)
            builder.AddRow(i == 3 ? float.NaN : (float)i, classify ? (object)(i % 2 == 0 ? "A" : "B") : 30.0 + i, i % 2 == 0 ? "even" : "odd");
        using var labeled = await builder.BuildInMemory();
        var queries = context.CreateTableBuilder();
        queries.CreateColumn(BrightDataType.Float, "feature");
        queries.CreateColumn(BrightDataType.String, "group");
        queries.AddRow(4.5f, "unseen");
        queries.AddRow(float.NaN, "even");
        using var table = await queries.BuildInMemory();
        var model = KumoTabularSmall.Load(context.LinearAlgebraProvider,
            Path.Combine(Environment.GetEnvironmentVariable(KumoCheckpointTheoryAttribute.DirectoryVariable)!,
                classify ? "classifier.pt" : "regressor.pt"));
        if (classify) {
            var (classes, probabilities) = await model.PredictClassesAsync(labeled, table);
            Assert.Equal(new object[] { "A", "B" }, classes);
            Assert.Equal(2, probabilities.Length);
            foreach (var row in probabilities) {
                Assert.Equal(2, row.Length);
                Assert.All(row, value => Assert.InRange(value, 0, 1));
                Assert.Equal(1f, row.Sum(), 5);
            }
        }
        else {
            var quantiles = await model.PredictQuantilesAsync(labeled, table);
            Assert.Equal(2, quantiles.Length);
            foreach (var row in quantiles) {
                Assert.Equal(999, row.Length);
                Assert.True(row.SequenceEqual(row.Order()));
                Assert.InRange(row[499], 20, 50);
            }
        }
    }

    [KumoCheckpointTheory]
    [InlineData(11)]
    public async Task MoreThanTenClassesAndQueryTargetIsolation(int numClasses)
    {
        using var context = new BrightDataContext(null, 0);
        var builder = context.CreateTableBuilder();
        builder.CreateColumn(BrightDataType.Float, "feature");
        builder.CreateColumn(BrightDataType.Int, "target").MetaData.SetTarget(true);
        for (int i = 0; i < numClasses; i++)
            builder.AddRow((float)i, i);
        using var train = await builder.BuildInMemory();
        var test = context.CreateTableBuilder();
        test.CreateColumnsFrom(train);
        test.AddRow(4.5f, -70);
        test.AddRow(4.5f, 900);
        using var query = await test.BuildInMemory();
        var model = KumoTabularSmall.Load(context.LinearAlgebraProvider, Path.Combine(
            Environment.GetEnvironmentVariable(KumoCheckpointTheoryAttribute.DirectoryVariable)!, "classifier.pt"));
        var (classes, probabilities) = await model.PredictClassesAsync(train, query, estimators: 1);
        Assert.Equal(Enumerable.Range(0, numClasses), classes.Cast<int>());
        Assert.Equal(numClasses, probabilities[0].Length);
        Assert.All(probabilities[0], p => Assert.InRange(p, 0, 1));
        Assert.Equal(1f, probabilities[0].Sum(), 5);
        for (int c = 0; c < classes.Length; c++)
            Assert.InRange(MathF.Abs(probabilities[0][c] - probabilities[1][c]), 0, 1e-6f);
    }

    // Reference: NVIDIA structured-data-models 73a880d, _KumoTabular on CPU, float32,
    // small v1.0.1 weights. Raw checkpoint outputs before the estimator recipe.
    [KumoCheckpointTheory]
    [MemberData(nameof(CheckpointProviders))]
    public void MatchesPretrainedReferenceAndIsIndependentOfOtherQueryRows(bool classifier, bool useAvx512)
    {
        using var context = new BrightDataContext(null, 0);
        if (useAvx512)
            context.UseAvx512();
        var path = Path.Combine(Environment.GetEnvironmentVariable(KumoCheckpointTheoryAttribute.DirectoryVariable)!,
            classifier ? "classifier.pt" : "regressor.pt");
        var model = KumoTabularSmall.Load(context.LinearAlgebraProvider, path);
        Assert.Equal(classifier, model.IsClassifier);
        float[][] train = [[0.5f,-1,1], [0,0,2], [-0.5f,1,float.NaN], [1,0,-1]];
        float[][] query = [[float.NaN,1,0], [0.25f,0,0.75f]];
        float[] labels = classifier ? [0,2,1,1] : [-1,0.5f,1,-0.5f];
        bool[] categories = [false,true,false];
        var actual = model.Forward(train, labels, query, categories);
        int[] columns = classifier ? [0,1,2,9] : [0,249,499,749,998];
        float[][] expected = classifier
            ? [[0.01156566f,0.81974626f,0.00781494f,-10.020947f], [0.24801421f,0.46903485f,0.36977038f,-11.897266f]]
            : [[-2.920344f,-0.19389492f,0.44159493f,0.91237223f,7.2879963f], [-2.4519732f,-0.52235013f,-0.03192212f,0.41042277f,3.6046228f]];
        Assert.Equal(expected.Length, actual.Length);
        for (int r = 0; r < actual.Length; r++) {
            Assert.Equal(classifier ? 10 : 999, actual[r].Length);
            for (int i = 0; i < columns.Length; i++)
                Assert.InRange(actual[r][columns[i]], expected[r][i] - 0.0002f, expected[r][i] + 0.0002f);
        }
        using var fit = model.PrepareContext(train, labels, categories);
        var alone = fit.Predict([query[1]]);
        var reordered = fit.Predict([query[1], query[0]]);
        Assert.Empty(fit.Predict([]));
        for (int i = 0; i < actual[0].Length; i++)
            Assert.InRange(MathF.Abs(reordered[1][i] - actual[0][i]), 0, 0.0002f);
        for (int i = 0; i < alone[0].Length; i++)
            Assert.InRange(MathF.Abs(alone[0][i] - actual[1][i]), 0, 0.0002f);
    }

    [Fact]
    public async Task UnknownAndMissingCategoriesKeepTheirMaskInAllEstimators()
    {
        using var context = new BrightDataContext(null, 0);
        var builder = context.CreateTableBuilder();
        var column = builder.CreateColumn(BrightDataType.Float, "category");
        column.MetaData.SetIsCategorical(true);
        builder.CreateColumn(BrightDataType.Int, "target").MetaData.SetTarget(true);
        for (int i = 0; i < 53; i++) builder.AddRow((float)Math.Min(i, 50), i % 2);
        builder.AddRow(float.NaN, 1);
        using var labeled = await builder.BuildInMemory();
        var test = context.CreateTableBuilder();
        test.CreateColumn(BrightDataType.Float, "category");
        test.AddRow(52f);
        test.AddRow(float.NaN);
        test.AddRow(50f);
        using var query = await test.BuildInMemory();
        var table = await KumoTable.Read(labeled, query, null);
        Assert.Equal(2, table.Columns.Count); // frequency feature and category code
        for (int e = 0; e < 4; e++) {
            var (train, rows, _) = table.Prepare([0, 1], e, new Random(0));
            Assert.All(train[^1], x => Assert.True(float.IsNaN(x)));
            Assert.All(rows[0], x => Assert.True(float.IsNaN(x)));
            Assert.All(rows[1], x => Assert.True(float.IsNaN(x)));
            Assert.All(rows[2], x => Assert.True(float.IsFinite(x)));
        }
        // NVIDIA Standardize._fit divides the centered sum of squares by the finite count.
        Assert.Equal((12d, 2d), KumoScaling.Moments([10, 14]));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task ReuseFittedTableWithOnlyConstantFeatures(bool classifier)
    {
        using var context = new BrightDataContext(null, 0);
        var model = KumoTabularSmall.Create(context.LinearAlgebraProvider, classifier);
        var builder = context.CreateTableBuilder();
        builder.CreateColumn(BrightDataType.Float, "constant");
        builder.CreateColumn(BrightDataType.Int, "target").MetaData.SetTarget(true);
        builder.AddRow(2f, 4);
        builder.AddRow(2f, 8);
        using var train = await builder.BuildInMemory();
        var other = context.CreateTableBuilder();
        other.CreateColumn(BrightDataType.Float, "constant");
        other.AddRow(3f);
        using var query = await other.BuildInMemory();
        using var fit = await model.FitAsync(train, estimators: 2);
        if (classifier) {
            var first = await fit.PredictClassesAsync(query);
            var second = await fit.PredictClassesAsync(train);
            var single = await model.PredictClassesAsync(train, query, estimators: 2);
            Assert.Equal(new object[] { 4, 8 }, first.Classes);
            Assert.Equal(1f, first.Probabilities[0].Sum(), 5);
            Assert.Equal(single.Probabilities[0], first.Probabilities[0]);
            Assert.Equal(first.Probabilities[0][0], second.Probabilities[1][0], 5);
        }
        else {
            var first = await fit.PredictQuantilesAsync(query);
            var second = await fit.PredictQuantilesAsync(train);
            Assert.All(first[0], x => Assert.True(double.IsFinite(x)));
            Assert.Equal(first[0][499], second[1][499], 4);
        }
    }
}
