using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Threading.Tasks;
using BrightData;
using BrightData.DataTable.Columns;

namespace BrightWire.Kumo;

/// <summary>Snapshot of the context schema, retained features and context-fitted categorical dictionaries.</summary>
internal sealed class KumoTableSchema
{
    internal sealed record Column(int Source, bool Categorical, double[] Values, Func<object, double> Encode);
    readonly BrightDataType[] _types;
    readonly string?[] _names;
    readonly uint _target;
    internal readonly List<Column> Columns = [];
    internal object[] Targets { get; }
    internal bool NumericTarget => _types[_target].IsNumeric();

    KumoTableSchema(IDataTable table, uint target, object[][] rows)
    {
        _types = table.ColumnTypes.ToArray();
        _names = table.ColumnMetaData.Select(x => x.GetName()).ToArray();
        _target = target;
        Targets = Array.ConvertAll(rows, row => row[target]);
        if (Targets.Any(KumoTable.Missing)) throw new ArgumentException("Missing context target");
        for (int c = 0; c < _types.Length; c++) {
            if (c == target) continue;
            bool categorical = ColumnTypeClassifier.IsCategorical(_types[c]) || table.ColumnMetaData[c].IsCategorical();
            var values = Array.ConvertAll(rows, row => row[c]);
            if (categorical) {
                var codes = values.Where(v => !KumoTable.Missing(v)).Distinct().Order(KumoTable.CategoryOrder)
                    .Select((v, i) => (v, i)).ToDictionary(x => x.v, x => x.i);
                double Encode(object v) => !KumoTable.Missing(v) && codes.TryGetValue(v, out int i) ? i : double.NaN;
                if (codes.Count > 50) {
                    var counts = new int[codes.Count];
                    foreach (var v in values)
                        if (!KumoTable.Missing(v)) counts[codes[v]]++;
                    Add(false, v => !KumoTable.Missing(v) && codes.TryGetValue(v, out int i) ? double.LogP1(counts[i]) : double.NaN);
                }
                Add(true, Encode);
            }
            else {
                if (!_types[c].IsNumeric()) throw new NotSupportedException($"Unsupported feature type {_types[c]} in column {c}");
                Add(false, v => {
                    double x = KumoTable.Missing(v) ? double.NaN : Convert.ToDouble(v, CultureInfo.InvariantCulture);
                    return double.IsInfinity(x) ? throw new ArgumentException("Infinite numeric feature") : x;
                });
            }

            void Add(bool category, Func<object, double> encode)
            {
                var encoded = Array.ConvertAll(values, x => encode(x));
                if (encoded.Length == 1 || encoded.Any(x => !x.Equals(encoded[0])))
                    Columns.Add(new(c, category, encoded, encode));
            }
        }
    }

    internal static async Task<KumoTableSchema> Fit(IDataTable context, uint? targetColumn)
    {
        ArgumentNullException.ThrowIfNull(context);
        var target = targetColumn ?? context.GetTargetColumn() ?? throw new ArgumentException("Specify the target column or mark it in the context table");
        if (target >= context.ColumnCount || context.RowCount == 0 || context.ColumnCount < 2)
            throw new ArgumentException("The context must contain labeled rows and at least one feature");
        var rows = new object[context.RowCount][];
        int i = 0;
        await foreach (var row in context.EnumerateRows()) rows[i++] = row.Values;
        return new(context, target, rows);
    }

    internal async Task<(double[][] Columns, object[]? Targets)> ReadQuery(IDataTable query, bool supervised = false)
    {
        ArgumentNullException.ThrowIfNull(query);
        bool hasTarget = query.ColumnCount == _types.Length;
        if (supervised && (!hasTarget || query.RowCount == 0))
            throw new ArgumentException("Training queries must be labeled rows with the context schema");
        if (!hasTarget && query.ColumnCount != _types.Length - 1)
            throw new ArgumentException("Query columns must match the context features in order");
        int QueryIndex(int c) => hasTarget || c < _target ? c : c - 1;
        for (int c = 0; c < _types.Length; c++) {
            if (c == _target && !supervised) continue;
            int q = QueryIndex(c);
            if (query.ColumnTypes[q] != _types[c] || query.ColumnMetaData[q].GetName() != _names[c])
                throw new ArgumentException($"Query column {q} does not match context column {c}");
        }
        var values = Columns.Select(_ => new double[query.RowCount]).ToArray();
        var targets = supervised ? new object[query.RowCount] : null;
        int r = 0;
        await foreach (var row in query.EnumerateRows()) {
            var fields = row.Values;
            if (targets != null) {
                targets[r] = fields[_target];
                if (KumoTable.Missing(targets[r])) throw new ArgumentException("Missing query target in supervised episode");
            }
            for (int c = 0; c < Columns.Count; c++) values[c][r] = Columns[c].Encode(fields[QueryIndex(Columns[c].Source)]);
            r++;
        }
        return (values, targets);
    }
}
