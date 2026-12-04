using System;
using System.Linq;
using System.Threading.Tasks;
using BrightData;

namespace BrightWire.Kumo;

public sealed partial class KumoTabularSmall
{
    /// <summary>Predict query class probabilities. The returned classes identify the probability
    /// columns. By default eight deterministic ensemble members combine their raw logits.</summary>
    public async Task<(object[] Classes, float[][] Probabilities)> PredictClassesAsync(IDataTable context, IDataTable query,
        uint? targetColumn = null, int estimators = 8, int seed = 0)
    {
        if (!IsClassifier) throw new InvalidOperationException("Classification requires the classifier checkpoint");
        using var fit = await CreateTablePredictor(context, targetColumn, estimators, seed, false);
        return await fit.PredictClassesAsync(query);
    }

    /// <summary>Predict 999 ordered quantiles per query, at levels 0.001 through 0.999,
    /// in the original target units. The middle entry (index 499) is the median.</summary>
    public async Task<double[][]> PredictQuantilesAsync(IDataTable context, IDataTable query,
        uint? targetColumn = null, int estimators = 8, int seed = 0)
    {
        if (IsClassifier) throw new InvalidOperationException("Regression requires the regressor checkpoint");
        using var fit = await CreateTablePredictor(context, targetColumn, estimators, seed, false);
        return await fit.PredictQuantilesAsync(query);
    }

    /// <summary>Fit the table transformations and encode each ensemble member's labeled
    /// context once. Dispose the returned predictor to release the provider weights and caches.</summary>
    public Task<KumoTablePredictor> FitAsync(IDataTable context, uint? targetColumn = null, int estimators = 8, int seed = 0)
        => CreateTablePredictor(context, targetColumn, estimators, seed, true);

    async Task<KumoTablePredictor> CreateTablePredictor(IDataTable context, uint? targetColumn, int estimators, int seed, bool retain)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(estimators);
        var schema = await KumoTableSchema.Fit(context, targetColumn);
        var predictor = new KumoTablePredictor(this, _lap, schema);
        try {
            predictor.Initialize(estimators, seed, retain);
            return predictor;
        }
        catch {
            predictor.Dispose();
            throw;
        }
    }

    internal static int[][] ColumnOrders(int count, int estimators, Random random)
    {
        if (count == 0) return Enumerable.Range(0, estimators).Select(_ => Array.Empty<int>()).ToArray();
        var basis = Enumerable.Range(0, count).ToArray();
        var rows = (int[])basis.Clone();
        random.Shuffle(basis);
        random.Shuffle(rows);
        var result = new int[estimators][];
        for (int e = 0; e < estimators; e++) {
            var order = result[e] = new int[Math.Min(500, count)];
            for (int c = 0; c < order.Length; c++)
                order[c] = basis[(e % count + count - rows[c]) % count];
        }
        return result;
    }

    internal static int[][] DrawCodebook(int classes, Random random)
    {
        int tasks = Math.Max((classes + 8) / 9, 4 * (int)Math.Ceiling(Math.Log10(classes)));
        int[][] best = [];
        (int Minimum, long Total) bestDistance = (-1, 0);
        int draws = classes <= 200 ? 50 : 1;
        for (int draw = 0; draw < draws; draw++) {
            var codes = new int[tasks][];
            var counts = new int[classes];
            for (int t = 0; t < tasks; t++) {
                var code = codes[t] = new int[classes];
                Array.Fill(code, 9);
                var chosen = Enumerable.Range(0, classes).OrderBy(i => counts[i] + 0.1 * random.NextDouble()).Take(9).ToArray();
                random.Shuffle(chosen);
                for (int i = 0; i < chosen.Length; i++) {
                    code[chosen[i]] = i;
                    counts[chosen[i]]++;
                }
            }
            if (draws == 1)
                return codes;
            (int Minimum, long Total) distance = (tasks, 0);
            for (int i = 0; i < classes; i++)
                for (int j = 0; j < i; j++) {
                    int d = codes.Count(code => code[i] != code[j]);
                    distance = (Math.Min(distance.Minimum, d), distance.Total + d);
                }
            if (distance.CompareTo(bestDistance) > 0) {
                best = codes;
                bestDistance = distance;
            }
        }
        return best;
    }
}
