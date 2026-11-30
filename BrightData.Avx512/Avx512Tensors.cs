using BrightData.LinearAlgebra;

namespace BrightData.Avx512
{
    /// <summary>A vector of the AVX-512 provider</summary>
    public class Avx512Vector(INumericSegment<float> data, Avx512LinearAlgebraProvider lap)
        : MutableVector<float, Avx512LinearAlgebraProvider>(data, lap)
    {
        /// <inheritdoc />
        public override IVector<float> Create(INumericSegment<float> segment) => new Avx512Vector(segment, Lap);
    }

    internal class Avx512Tensor3D(INumericSegment<float> data, uint depth, uint rowCount, uint columnCount, Avx512LinearAlgebraProvider lap)
        : MutableTensor3D<float, Avx512LinearAlgebraProvider>(data, depth, rowCount, columnCount, lap);

    internal class Avx512Tensor4D(INumericSegment<float> data, uint count, uint depth, uint rows, uint columns, Avx512LinearAlgebraProvider lap)
        : MutableTensor4D<float, Avx512LinearAlgebraProvider>(data, count, depth, rows, columns, lap);
}
