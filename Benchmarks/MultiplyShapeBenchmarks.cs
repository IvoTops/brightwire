using BenchmarkDotNet.Attributes;
using BrightData;
using BrightData.LinearAlgebra;

#pragma warning disable CS8618 // Non-nullable field must contain a non-null value when exiting constructor. Consider declaring as nullable.

namespace Benchmarks
{
    /// <summary>
    /// The default provider's public Multiply (the result's allocation and disposal included) over shapes that take its different
    /// routes: a batch of rows times a layer's weights, a narrow shared dimension, a column times a row (the outer product, whose
    /// wide result once took the route made for batches of rows and lost by it), a matrix times a vector, and a result too wide
    /// for the route that splits the work by rows only.
    /// </summary>
    public class MultiplyShapeBenchmarks
    {
        /// <summary>A rows x shared matrix times a shared x columns matrix</summary>
        public record Shape(int Rows, int Shared, int Columns)
        {
            public override string ToString() => $"{Rows}x{Shared} * {Shared}x{Columns}";
        }

        public static IEnumerable<Shape> Shapes => [
            new(512, 256, 64),
            new(1000, 64, 130),
            new(650, 1285, 256),
            new(256, 1, 4096),
            new(4096, 1024, 1),
            new(512, 64, 4096),
            new(256, 64, 64)
        ];

        [ParamsSource(nameof(Shapes))]
        public Shape Size { get; set; }

        BrightDataContext _context;
        IMatrix<float> _left, _right;

        [GlobalSetup]
        public void GlobalSetup()
        {
            _context = new BrightDataContext(null, 0);
            var lap = _context.LinearAlgebraProvider;
            _left = lap.CreateMatrix((uint)Size.Rows, (uint)Size.Shared, (i, j) => ((i * 31 + j * 17) % 23) * 0.05f - 0.5f);
            _right = lap.CreateMatrix((uint)Size.Shared, (uint)Size.Columns, (i, j) => ((i * 13 + j * 29) % 19) * 0.05f - 0.4f);
        }

        [GlobalCleanup]
        public void GlobalCleanup()
        {
            _left?.Dispose();
            _right?.Dispose();
            _context?.Dispose();
        }

        [Benchmark]
        public float Multiply()
        {
            using var ret = _left.Multiply(_right);
            return ret[0, 0];
        }
    }
}
