using System.Diagnostics.CodeAnalysis;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using BrightData.Helper;
using BrightData.LinearAlgebra;

namespace BrightData.Avx512
{
    /// <summary>
    /// Linear algebra provider on 512 bit vectors (Vector512 and the AVX-512F intrinsics): matrix multiplication, the element wise
    /// operations, the reductions and the activation functions. Operations it does not override run as in the default provider.
    /// </summary>
    public unsafe class Avx512LinearAlgebraProvider : LinearAlgebraProvider<float>
    {
        /// <summary>
        /// True when this machine can run the provider: AVX-512 with 512 bit vectors enabled in the runtime
        /// </summary>
        public static bool IsSupported => Avx512F.IsSupported && Vector512.IsHardwareAccelerated;

        /// <inheritdoc />
        public Avx512LinearAlgebraProvider(BrightDataContext context) : base(context)
        {
            if (!IsSupported)
                throw new PlatformNotSupportedException("The AVX-512 linear algebra provider needs a CPU with AVX-512 and a runtime that uses 512 bit vectors");
        }

        /// <inheritdoc />
        public override string ProviderName => "avx512";

        /// <summary>
        /// The most threads one operation uses (the larger operations only; small ones stay on the calling thread). 1 keeps everything
        /// on the calling thread. Results do not depend on it.
        /// </summary>
        public int MaxDegreeOfParallelism
        {
            get;
            set => field = Math.Max(1, value);
        } = Environment.ProcessorCount;

        /// <inheritdoc />
        [DynamicallyAccessedMembers(DynamicallyAccessedMemberTypes.PublicConstructors | DynamicallyAccessedMemberTypes.NonPublicConstructors)]
        public override Type VectorType { get; } = typeof(Avx512Vector);

        /// <inheritdoc />
        [DynamicallyAccessedMembers(DynamicallyAccessedMemberTypes.PublicConstructors | DynamicallyAccessedMemberTypes.NonPublicConstructors)]
        public override Type MatrixType { get; } = typeof(Avx512Matrix);

        /// <inheritdoc />
        [DynamicallyAccessedMembers(DynamicallyAccessedMemberTypes.PublicConstructors | DynamicallyAccessedMemberTypes.NonPublicConstructors)]
        public override Type Tensor3DType { get; } = typeof(Avx512Tensor3D);

        /// <inheritdoc />
        [DynamicallyAccessedMembers(DynamicallyAccessedMemberTypes.PublicConstructors | DynamicallyAccessedMemberTypes.NonPublicConstructors)]
        public override Type Tensor4DType { get; } = typeof(Avx512Tensor4D);

        /// <inheritdoc />
        public override IVector<float> CreateVector(INumericSegment<float> data) => new Avx512Vector(data, this);

        /// <inheritdoc />
        public override IMatrix<float> CreateMatrix(uint rowCount, uint columnCount, INumericSegment<float> data) => new Avx512Matrix(data, rowCount, columnCount, this);

        /// <inheritdoc />
        public override ITensor3D<float> CreateTensor3D(uint depth, uint rowCount, uint columnCount, INumericSegment<float> data) => new Avx512Tensor3D(data, depth, rowCount, columnCount, this);

        /// <inheritdoc />
        public override ITensor4D<float> CreateTensor4D(uint count, uint depth, uint rowCount, uint columnCount, INumericSegment<float> data) => new Avx512Tensor4D(data, count, depth, rowCount, columnCount, this);

        /// <summary>A new segment's memory as a span</summary>
        internal static Span<float> SpanOf(INumericSegment<float> segment)
        {
            var (array, offset, stride) = segment.GetUnderlyingArray();
            if (array is null || stride != 1)
                throw new InvalidOperationException("Expected a segment with its own array");
            return new Span<float>(array, (int)offset, (int)segment.Size);
        }

        /// <summary>A new segment with op applied to every value</summary>
        INumericSegment<float> Map<TOp>(IReadOnlyNumericSegment<float> tensor, TOp op, int grain) where TOp : struct, IUnaryOp
        {
            var ret = CreateSegment(tensor.Size, false);
            var threads = MaxDegreeOfParallelism;
            tensor.ApplyReadOnlySpan(x => Kernels.Run(x, SpanOf(ret), op, threads, grain));
            return ret;
        }

        /// <summary>op applied to every value, in place</summary>
        void MapInPlace<TOp>(INumericSegment<float> tensor, TOp op, int grain) where TOp : struct, IUnaryOp
        {
            var threads = MaxDegreeOfParallelism;
            tensor.ApplySpan(true, x => Kernels.Run(x, x, op, threads, grain));
        }

        /// <summary>A new segment with op applied to every pair of values</summary>
        INumericSegment<float> Zip<TOp>(IReadOnlyNumericSegment<float> tensor1, IReadOnlyNumericSegment<float> tensor2, TOp op) where TOp : struct, IBinaryOp
        {
            if (tensor1.Size != tensor2.Size)
                throw new ArgumentException("Segments were different sizes");
            var ret = CreateSegment(tensor1.Size, false);
            var threads = MaxDegreeOfParallelism;
            tensor1.ApplyReadOnlySpans(tensor2, (x, y) => Kernels.Run(x, y, SpanOf(ret), op, threads, Kernels.CheapGrain));
            return ret;
        }

        /// <summary>op applied to every pair of values, into the first segment</summary>
        void ZipInPlace<TOp>(INumericSegment<float> target, IReadOnlyNumericSegment<float> other, TOp op) where TOp : struct, IBinaryOp
        {
            if (target.Size != other.Size)
                throw new ArgumentException("Segments were different sizes");
            var threads = MaxDegreeOfParallelism;
            target.ApplySpans(true, other, (x, y) => Kernels.Run(x, y, x, op, threads, Kernels.CheapGrain));
        }

        /// <inheritdoc />
        public override INumericSegment<float> Add(IReadOnlyNumericSegment<float> tensor, IReadOnlyNumericSegment<float> tensor2) => Zip(tensor, tensor2, new AddOp());

        /// <inheritdoc />
        public override INumericSegment<float> Add(IReadOnlyNumericSegment<float> tensor, IReadOnlyNumericSegment<float> tensor2, float coefficient1, float coefficient2) => Zip(tensor, tensor2, new AddScaledOp(coefficient1, coefficient2));

        /// <inheritdoc />
        public override INumericSegment<float> Add(IReadOnlyNumericSegment<float> tensor, float scalar) => Map(tensor, new AddScalarOp(scalar), Kernels.CheapGrain);

        /// <inheritdoc />
        public override void AddInPlace(INumericSegment<float> target, IReadOnlyNumericSegment<float> other) => ZipInPlace(target, other, new AddOp());

        /// <inheritdoc />
        public override void AddInPlace(INumericSegment<float> target, IReadOnlyNumericSegment<float> other, float coefficient1, float coefficient2) => ZipInPlace(target, other, new AddScaledOp(coefficient1, coefficient2));

        /// <inheritdoc />
        public override void AddInPlace(INumericSegment<float> target, float scalar) => MapInPlace(target, new AddScalarOp(scalar), Kernels.CheapGrain);

        /// <inheritdoc />
        public override void MultiplyInPlace(INumericSegment<float> target, float scalar) => MapInPlace(target, new MultiplyScalarOp(scalar), Kernels.CheapGrain);

        /// <inheritdoc />
        public override INumericSegment<float> Multiply(IReadOnlyNumericSegment<float> target, float scalar) => Map(target, new MultiplyScalarOp(scalar), Kernels.CheapGrain);

        /// <inheritdoc />
        public override INumericSegment<float> Subtract(IReadOnlyNumericSegment<float> tensor1, IReadOnlyNumericSegment<float> tensor2) => Zip(tensor1, tensor2, new SubtractOp());

        /// <inheritdoc />
        public override INumericSegment<float> Subtract(IReadOnlyNumericSegment<float> tensor1, IReadOnlyNumericSegment<float> tensor2, float coefficient1, float coefficient2) => Zip(tensor1, tensor2, new SubtractScaledOp(coefficient1, coefficient2));

        /// <inheritdoc />
        public override void SubtractInPlace(INumericSegment<float> tensor1, IReadOnlyNumericSegment<float> tensor2) => ZipInPlace(tensor1, tensor2, new SubtractOp());

        /// <inheritdoc />
        public override void SubtractInPlace(INumericSegment<float> tensor1, IReadOnlyNumericSegment<float> tensor2, float coefficient1, float coefficient2) => ZipInPlace(tensor1, tensor2, new SubtractScaledOp(coefficient1, coefficient2));

        /// <inheritdoc />
        public override INumericSegment<float> PointwiseMultiply(IReadOnlyNumericSegment<float> tensor1, IReadOnlyNumericSegment<float> tensor2) => Zip(tensor1, tensor2, new MultiplyOp());

        /// <inheritdoc />
        public override void PointwiseMultiplyInPlace(INumericSegment<float> tensor1, IReadOnlyNumericSegment<float> tensor2) => ZipInPlace(tensor1, tensor2, new MultiplyOp());

        /// <inheritdoc />
        public override INumericSegment<float> PointwiseDivide(IReadOnlyNumericSegment<float> tensor1, IReadOnlyNumericSegment<float> tensor2) => Zip(tensor1, tensor2, new DivideOp());

        /// <inheritdoc />
        public override void PointwiseDivideInPlace(INumericSegment<float> tensor1, IReadOnlyNumericSegment<float> tensor2) => ZipInPlace(tensor1, tensor2, new DivideOp());

        /// <inheritdoc />
        public override float DotProduct(IReadOnlyNumericSegment<float> tensor1, IReadOnlyNumericSegment<float> tensor2) => tensor1.ReduceReadOnlySpans(tensor2, (x, y) => Kernels.Sum(x, y, new DotOp()));

        /// <inheritdoc />
        public override INumericSegment<float> Sqrt(IReadOnlyNumericSegment<float> tensor, float? adjustment = null) => Map(tensor, new SqrtOp(adjustment ?? Math<float>.AlmostZero), Kernels.CheapGrain);

        /// <inheritdoc />
        // a missing limit is the largest (smallest) float, as in the default provider: an infinity is brought back to it
        public override void ConstrainInPlace(INumericSegment<float> tensor, float? minValue, float? maxValue) => MapInPlace(tensor, new ConstrainOp(minValue ?? float.MinValue, maxValue ?? float.MaxValue), Kernels.CheapGrain);

        /// <inheritdoc />
        public override float Sum(IReadOnlyNumericSegment<float> tensor) => tensor.ApplyReadOnlySpan(x => Kernels.Sum(x, new SumOp()));

        /// <inheritdoc />
        public override float Average(IReadOnlyNumericSegment<float> tensor) => tensor.Size == 0 ? 0f : Sum(tensor) / tensor.Size;

        /// <inheritdoc />
        public override float L1Norm(IReadOnlyNumericSegment<float> tensor) => tensor.ApplyReadOnlySpan(x => Kernels.Sum(x, new SumAbsOp()));

        /// <inheritdoc />
        public override float L2Norm(IReadOnlyNumericSegment<float> tensor) => MathF.Sqrt(tensor.ApplyReadOnlySpan(x => Kernels.Sum(x, new SumSquaresOp())));

        /// <inheritdoc />
        public override float StdDev(IReadOnlyNumericSegment<float> tensor, float? mean)
        {
            if (tensor.Size == 0)
                return 0f;
            var average = mean ?? Average(tensor);
            return MathF.Sqrt(tensor.ApplyReadOnlySpan(x => Kernels.Sum(x, new SumSquaredDeviationOp(average))) / tensor.Size);
        }

        /// <inheritdoc />
        public override bool IsEntirelyFinite(IReadOnlyNumericSegment<float> tensor) => tensor.ApplyReadOnlySpan(x => {
            fixed (float* ptr = x)
                return Kernels.IsEntirelyFinite(ptr, x.Length);
        });

        /// <inheritdoc />
        public override float CosineDistance(IReadOnlyNumericSegment<float> tensor1, IReadOnlyNumericSegment<float> tensor2) => tensor1.ReduceReadOnlySpans(tensor2, (x, y) => {
            if (x.Length != y.Length)
                throw new ArgumentException($"Spans were of different size: ({x.Length} vs {y.Length})");
            fixed (float* xp = x)
            fixed (float* yp = y) {
                var (xy, xx, yy) = Kernels.DotAndNorms(xp, yp, x.Length);
                return 1f - xy / (MathF.Sqrt(xx) * MathF.Sqrt(yy));
            }
        });

        /// <inheritdoc />
        public override float EuclideanDistance(IReadOnlyNumericSegment<float> tensor1, IReadOnlyNumericSegment<float> tensor2) => MathF.Sqrt(SquaredEuclideanDistance(tensor1, tensor2));

        /// <inheritdoc />
        public override float SquaredEuclideanDistance(IReadOnlyNumericSegment<float> tensor1, IReadOnlyNumericSegment<float> tensor2) => tensor1.ReduceReadOnlySpans(tensor2, (x, y) => Kernels.Sum(x, y, new SumSquaredDifferenceOp()));

        /// <inheritdoc />
        public override float MeanSquaredDistance(IReadOnlyNumericSegment<float> tensor1, IReadOnlyNumericSegment<float> tensor2)
        {
            if (tensor1.Size == 0)
                throw new ArgumentException("Zero length", nameof(tensor1));
            return SquaredEuclideanDistance(tensor1, tensor2) / tensor1.Size;
        }

        /// <inheritdoc />
        public override float ManhattanDistance(IReadOnlyNumericSegment<float> tensor1, IReadOnlyNumericSegment<float> tensor2) => tensor1.ReduceReadOnlySpans(tensor2, (x, y) => Kernels.Sum(x, y, new SumAbsDifferenceOp()));

        /// <inheritdoc />
        public override INumericSegment<float> Abs(IReadOnlyNumericSegment<float> tensor) => Map(tensor, new AbsOp(), Kernels.CheapGrain);

        /// <inheritdoc />
        public override INumericSegment<float> Log(IReadOnlyNumericSegment<float> tensor) => Map(tensor, new LogOp(), Kernels.CostlyGrain);

        /// <inheritdoc />
        public override INumericSegment<float> Exp(IReadOnlyNumericSegment<float> tensor) => Map(tensor, new ExpOp(), Kernels.CostlyGrain);

        /// <inheritdoc />
        public override INumericSegment<float> Squared(IReadOnlyNumericSegment<float> tensor) => Map(tensor, new SquaredOp(), Kernels.CheapGrain);

        /// <inheritdoc />
        public override INumericSegment<float> Sigmoid(IReadOnlyNumericSegment<float> tensor) => Map(tensor, new SigmoidOp(), Kernels.CostlyGrain);

        /// <inheritdoc />
        public override INumericSegment<float> SigmoidDerivative(IReadOnlyNumericSegment<float> tensor) => Map(tensor, new SigmoidDerivativeOp(), Kernels.CostlyGrain);

        /// <inheritdoc />
        public override INumericSegment<float> Tanh(IReadOnlyNumericSegment<float> tensor) => Map(tensor, new TanhOp(), Kernels.CostlyGrain);

        /// <inheritdoc />
        public override INumericSegment<float> TanhDerivative(IReadOnlyNumericSegment<float> tensor) => Map(tensor, new TanhDerivativeOp(), Kernels.CostlyGrain);

        /// <inheritdoc />
        public override INumericSegment<float> Relu(IReadOnlyNumericSegment<float> tensor) => Map(tensor, new ReluOp(), Kernels.CheapGrain);

        /// <inheritdoc />
        public override INumericSegment<float> ReluDerivative(IReadOnlyNumericSegment<float> tensor) => Map(tensor, new ReluDerivativeOp(), Kernels.CheapGrain);

        /// <inheritdoc />
        public override INumericSegment<float> LeakyRelu(IReadOnlyNumericSegment<float> tensor) => Map(tensor, new LeakyReluOp(), Kernels.CheapGrain);

        /// <inheritdoc />
        public override INumericSegment<float> LeakyReluDerivative(IReadOnlyNumericSegment<float> tensor) => Map(tensor, new LeakyReluDerivativeOp(), Kernels.CheapGrain);

        /// <inheritdoc />
        public override INumericSegment<float> Softmax(IReadOnlyNumericSegment<float> tensor)
        {
            var ret = CreateSegment(tensor.Size, false);
            if (tensor.Size == 0)
                return ret;

            // exp(x - max), then divided by their sum (left as they are when the sum is zero)
            var threads = MaxDegreeOfParallelism;
            tensor.ApplyReadOnlySpan(x => {
                var result = SpanOf(ret);
                float max;
                fixed (float* ptr = x)
                    max = Kernels.Max(ptr, x.Length);
                Kernels.Run(x, result, new ExpMinusOp(max), threads, Kernels.CostlyGrain);
                var sum = Kernels.Sum(result, new SumOp());
                if (sum != 0f)
                    Kernels.Run(result, result, new MultiplyScalarOp(1f / sum), threads, Kernels.CheapGrain);
            });
            return ret;
        }

        /// <inheritdoc />
        public override void RoundInPlace(INumericSegment<float> tensor, float lower, float upper) => MapInPlace(tensor, new RoundOp(lower, upper), Kernels.CheapGrain);

        /// <inheritdoc />
        public override void L1Regularisation(INumericSegment<float> segment, float coefficient)
        {
            coefficient = MathF.Abs(coefficient);
            if (coefficient != 0f)
                MapInPlace(segment, new L1RegularisationOp(coefficient), Kernels.CheapGrain);
        }
    }
}
