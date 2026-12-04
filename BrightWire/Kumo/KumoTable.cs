using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using BrightData;

namespace BrightWire.Kumo;

/// <summary>Context-fitted column encoding. The query may omit the target or have the context schema.</summary>
internal sealed record KumoTable(List<(double[] Values, bool Categorical)> Columns, object[] Targets, int QueryRows, object[]? QueryTargets)
{
    internal static async Task<KumoTable> Read(IDataTable context, IDataTable query, uint? targetColumn, bool supervised = false)
    {
        var schema = await KumoTableSchema.Fit(context, targetColumn);
        var (columns, targets) = await schema.ReadQuery(query, supervised);
        return new(schema.Columns.Select((col, i) =>
            (col.Values.Concat(columns[i]).ToArray(), col.Categorical)).ToList(), schema.Targets, (int)query.RowCount, targets);
    }

    internal static IComparer<object> CategoryOrder { get; } = Comparer<object>.Create((a, b) =>
        a is string x && b is string y ? StringComparer.Ordinal.Compare(x, y) : Comparer<object>.Default.Compare(a, b));

    internal static bool Missing(object? value) => value is null or DBNull || value is float f && float.IsNaN(f) || value is double d && double.IsNaN(d);

    internal (float[][] Context, float[][] Query, bool[] Categorical) Prepare(int[] order, int estimator, Random random)
    {
        // With only constant columns the row readouts and the ICL label embeddings still run.
        var rows = new float[Targets.Length + QueryRows][];
        for (int r = 0; r < rows.Length; r++)
            rows[r] = new float[order.Length];
        var categorical = new bool[order.Length];
        for (int c = 0; c < order.Length; c++) {
            var column = Columns[order[c]];
            var values = KumoScaling.Transform(column.Values, Targets.Length, estimator % 4);
            var sign = !column.Categorical && random.Next(2) == 1 ? -1 : 1;
            for (int r = 0; r < rows.Length; r++)
                rows[r][c] = (float)(values[r] * sign);
            categorical[c] = column.Categorical;
        }
        return (rows[..Targets.Length], rows[Targets.Length..], categorical);
    }
}
