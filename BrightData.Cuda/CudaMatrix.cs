using System.Collections.Generic;
using System.Diagnostics;
using BrightData.Cuda.CudaToolkit.Types;
using BrightData.Cuda.CudaToolkit;
using BrightData.LinearAlgebra;
using System.Linq;
using CommunityToolkit.HighPerformance.Buffers;

namespace BrightData.Cuda
{
    /// <inheritdoc />
    /// <inheritdoc />
    public unsafe class CudaMatrix(INumericSegment<float> data, uint rows, uint columns, CudaLinearAlgebraProvider lap) 
        : MutableMatrix<float, CudaLinearAlgebraProvider>(data, rows, columns, lap)
    {
        new CudaLinearAlgebraProvider Lap { get; } = lap;

        /// <summary>
        /// Associated CUDA provider
        /// </summary>
        public CudaProvider Provider = lap.Provider;

        /// <inheritdoc />
        public override INumericSegment<float> GetColumn(uint index)
        {
            var segment = (CudaTensorSegment)Segment;
            var ptr = segment.DeviceMemory.Offset(index * RowCount, RowCount);
            return new CudaTensorSegment(ptr, Provider);
        }

        /// <inheritdoc />
        public override IReadOnlyNumericSegment<float> GetReadOnlyColumn(uint index)
        {
            var segment = (CudaTensorSegment)Segment;
            var ptr = segment.DeviceMemory.Offset(index * RowCount, RowCount);
            return new CudaTensorSegment(ptr, Provider);
        }

        /// <inheritdoc />
        public override IReadOnlyNumericSegment<float> GetReadOnlyRow(uint index) => Lap.GetNonContinuousSegment(Segment, index, RowCount, ColumnCount);

        /// <inheritdoc />
        public override System.ReadOnlySpan<float> GetRowSpan(uint rowIndex, ref SpanOwner<float> temp)
        {
            using var row = GetReadOnlyRow(rowIndex);
            return row.GetSpan(ref temp, out _);
        }

        /// <inheritdoc />
        public override IMatrix<float> Transpose()
        {
            using var ret = Provider.AllocateOwned(RowCount * ColumnCount);
            float alpha = 1.0f, beta = 0.0f;
            CudaBlasNativeMethods.cublasSgeam(Provider.Blas,
                Operation.Transpose,
                Operation.NonTranspose,
                (int)ColumnCount,
                (int)RowCount,
                ref alpha,
                Segment.GetDevicePointer(),
                (int)RowCount,
                ref beta,
                new CuDevicePtr(0),
                (int)ColumnCount,
                ret.DevicePointer,
                (int)ColumnCount
            ).CheckResult();
            return Lap.CreateMatrix(ColumnCount, RowCount, new CudaTensorSegment(ret, Provider));
        }

        /// <inheritdoc />
        public override IVector<float> Multiply(IVector<float> vector)
        {
            if (vector.Size != ColumnCount)
                throw new System.ArgumentException("Matrix columns must match the vector length", nameof(vector));
            var (ptr, stride) = vector.Segment.GetDeviceMemory();
            var matrixPtr = Segment.GetDeviceMemoryPtr();
            int rows = checked((int)RowCount);
            float alpha = 1.0f, beta = 0f;

            using var result = Provider.AllocateOwned(RowCount);
            CudaBlasNativeMethods.cublasSgemv_v2(Provider.Blas,
                Operation.NonTranspose,
                rows,
                (int)ColumnCount,
                ref alpha,
                matrixPtr.DevicePointer,
                rows,
                ptr.DevicePointer,
                (int)stride,
                ref beta,
                result.DevicePointer,
                1
            ).CheckResult();
            return new CudaVector(Lap.CreateCudaTensorSegment(result), Lap);
        }

        /// <inheritdoc />
        public override INumericSegment<float>[] SoftmaxDerivativePerRow(IReadOnlyNumericSegment<float>[] rows)
        {
            uint size = rows[0].Size, rowCount = RowCount;
            using var singleBlock = Provider.AllocateOwned(checked(size * rowCount));
            var ret = new INumericSegment<float>[rowCount];
            var derivatives = Lap.MultiSoftmaxDerivative(rows);
            try {
                for (uint i = 0; i < rowCount; i++) {
                    var derivative = derivatives[i];
                    var derivativePtr = derivative.Segment.GetDeviceMemoryPtr();
                    var (ptr, stride) = GetRow(i).GetDeviceMemory();

                    float alpha = 1.0f, beta = 0f;
                    var result = CudaProvider.Offset(singleBlock, i * size, size, retain: true);
                    ret[i] = Lap.CreateCudaTensorSegment(result);
                    CudaBlasNativeMethods.cublasSgemv_v2(Provider.Blas,
                        Operation.NonTranspose,
                        (int)size,
                        (int)size,
                        ref alpha,
                        derivativePtr.DevicePointer,
                        (int)size,
                        ptr.DevicePointer,
                        (int)stride,
                        ref beta,
                        result.DevicePointer,
                        1
                    ).CheckResult();
                }
                return ret;
            }
            catch {
                foreach (var row in ret) row?.Dispose();
                throw;
            }
            finally {
                foreach (var derivative in derivatives) derivative.Dispose();
            }
        }

        /// <inheritdoc />
        public override void AddToEachColumn(IReadOnlyNumericSegment<float> segment)
        {
            Provider.AddToEachColumn(Segment.GetDeviceMemoryPtr(), segment.GetDeviceMemoryPtr(), RowCount, ColumnCount);
        }

        /// <inheritdoc />
        public override void AddToEachRow(IReadOnlyNumericSegment<float> segment)
        {
            Provider.AddToEachRow(Segment.GetDeviceMemoryPtr(), segment.GetDeviceMemoryPtr(), RowCount, ColumnCount);
        }

        /// <inheritdoc />
        public override void MultiplyEachColumnWith(IReadOnlyNumericSegment<float> segment)
        {
            Provider.MultiplyByEachColumn(Segment.GetDeviceMemoryPtr(), segment.GetDeviceMemoryPtr(), RowCount, ColumnCount);
        }

        /// <inheritdoc />
        public override void MultiplyEachRowWith(IReadOnlyNumericSegment<float> segment)
        {
            Provider.MultiplyByEachRow(Segment.GetDeviceMemoryPtr(), segment.GetDeviceMemoryPtr(), RowCount, ColumnCount);
        }

        /// <inheritdoc />
        public override void SubtractRowVector(IReadOnlyNumericSegment<float> rowVector)
        {
            Provider.SubtractRowVector(Segment.GetDeviceMemoryPtr(), rowVector.GetDeviceMemoryPtr(), RowCount, ColumnCount);
        }

        /// <inheritdoc />
        public override IMatrix<float> GetNewMatrixFromColumns(IEnumerable<uint> columnIndices)
        {
            uint offset = 0;
            var indices = columnIndices.ToList();
            using var ret = Provider.AllocateOwned(RowCount * (uint)indices.Count);
            foreach (var item in indices) {
                ret.DeviceVariable.CopyToDevice(Segment.GetDeviceVariable(), Helper.DeviceMemoryBlockBase.Bytes((long)item * RowCount), Helper.DeviceMemoryBlockBase.Bytes(offset), Helper.DeviceMemoryBlockBase.Bytes(RowCount));
                offset += RowCount;
            }
            return Lap.CreateMatrix(RowCount, (uint)indices.Count, Lap.CreateCudaTensorSegment(ret));
        }

        /// <inheritdoc />
        public override IMatrix<float> GetNewMatrixFromRows(IEnumerable<uint> rowIndices)
        {
            int offset = 0;
            var indices = rowIndices.ToList();
            using var ret = Provider.AllocateOwned(ColumnCount * (uint)indices.Count);
            foreach (var item in indices) {
                CudaBlasNativeMethods.cublasScopy_v2(Provider.Blas,
                    n: (int)ColumnCount,
                    x: Segment.GetDevicePointer() + Helper.DeviceMemoryBlockBase.Bytes(item),
                    incx: (int)RowCount,
                    y: ret.DevicePointer + Helper.DeviceMemoryBlockBase.Bytes(offset),
                    incy: indices.Count
                ).CheckResult();
                offset += 1;
            }
            return Lap.CreateMatrix((uint)indices.Count, ColumnCount, Lap.CreateCudaTensorSegment(ret));
        }

        /// <inheritdoc />
        public override IMatrix<float> Multiply(IMatrix<float> other)
        {
            using var ret = Provider.AllocateOwned(RowCount * other.ColumnCount);
            int rowsA = (int)RowCount, columnsARowsB = (int)ColumnCount, columnsB = (int)other.ColumnCount;

            float alpha = 1.0f, beta = 0.0f;
            CudaBlasNativeMethods.cublasSgemm_v2(Provider.Blas,
                Operation.NonTranspose,
                Operation.NonTranspose,
                rowsA,
                columnsB,
                columnsARowsB,
                ref alpha,
                Segment.GetDevicePointer(),
                rowsA,
                other.Segment.GetDevicePointer(),
                columnsARowsB,
                ref beta,
                ret.DevicePointer,
                rowsA
            ).CheckResult();
            return Lap.CreateMatrix(RowCount, other.ColumnCount, Lap.CreateCudaTensorSegment(ret));
        }

        /// <inheritdoc />
        public override IMatrix<float> TransposeAndMultiply(IMatrix<float> other)
        {
            using var ret = Provider.AllocateOwned(RowCount * other.RowCount);
            int rowsA = (int)RowCount, columnsARowsB = (int)ColumnCount, rowsB = (int)other.RowCount;

            float alpha = 1.0f, beta = 0.0f;
            CudaBlasNativeMethods.cublasSgemm_v2(Provider.Blas,
                Operation.NonTranspose,
                Operation.Transpose,
                rowsA,
                rowsB,
                columnsARowsB,
                ref alpha,
                Segment.GetDevicePointer(),
                rowsA,
                other.Segment.GetDevicePointer(),
                rowsB,
                ref beta,
                ret.DevicePointer,
                rowsA
            ).CheckResult();
            return Lap.CreateMatrix(RowCount, other.RowCount, Lap.CreateCudaTensorSegment(ret));
        }

        /// <inheritdoc />
        public override IMatrix<float> TransposeThisAndMultiply(IMatrix<float> other)
        {
            using var ret = Provider.AllocateOwned(ColumnCount * other.ColumnCount);
            int rowsA = (int)RowCount, columnsA = (int)ColumnCount, columnsB = (int)other.ColumnCount, rowsB = (int)other.RowCount;

            float alpha = 1.0f, beta = 0.0f;
            CudaBlasNativeMethods.cublasSgemm_v2(Provider.Blas,
                Operation.Transpose,
                Operation.NonTranspose,
                columnsA,
                columnsB,
                rowsB,
                ref alpha,
                Segment.GetDevicePointer(),
                rowsA,
                other.Segment.GetDevicePointer(),
                rowsB,
                ref beta,
                ret.DevicePointer,
                columnsA
            ).CheckResult();
            return Lap.CreateMatrix(ColumnCount, other.ColumnCount, Lap.CreateCudaTensorSegment(ret));
        }

        /// <inheritdoc />
        public override IVector<float> GetDiagonal()
        {
            var ret = Provider.Diagonal(Segment.GetDeviceMemoryPtr(), RowCount, ColumnCount);
            return Lap.CreateVector(Lap.CreateCudaTensorSegment(ret));
        }

        /// <inheritdoc />
        public override IVector<float> RowSums()
        {
            var ret = Provider.SumRows(Segment.GetDeviceMemoryPtr(), RowCount, ColumnCount, null);
            return Lap.CreateVector(Lap.CreateCudaTensorSegment(ret));
        }

        /// <inheritdoc />
        public override IVector<float> ColumnSums()
        {
            var ret = Provider.SumColumns(Segment.GetDeviceMemoryPtr(), RowCount, ColumnCount, null);
            return Lap.CreateVector(Lap.CreateCudaTensorSegment(ret));
        }

        /// <inheritdoc />
        public override (IMatrix<float> U, IVector<float> S, IMatrix<float> VT) Svd()
        {
            var solver = Provider.Solver;
            var rows = RowCount;
            var columns = ColumnCount;

            // find the size of the required buffer
            var bufferSize = 0;
            CudaSolveNativeMethods.Dense.cusolverDnSgesvd_bufferSize(solver, (int)rows, (int)columns, ref bufferSize);
            var mn = System.Math.Min(rows, columns);

            using var s = Provider.AllocateOwned(mn);
            using var u = Provider.AllocateOwned(checked(rows * rows));
            using var vt = Provider.AllocateOwned(checked(columns * columns));
            using var buffer = Provider.Allocate((uint)bufferSize);
            using var rwork = Provider.Allocate(mn);
            using var a = Provider.Allocate(checked(rows * columns));
            using var devInfo = new CudaDeviceVariable<int>(1);
            a.CopyToDevice(Segment.GetDeviceMemoryPtr());
            CudaSolveNativeMethods.Dense.cusolverDnSgesvd(solver,
                'A',
                'A',
                (int)rows,
                (int)columns,
                a.DevicePointer,
                (int)rows,
                s.DevicePointer,
                u.DevicePointer,
                (int)rows,
                vt.DevicePointer,
                (int)columns,
                buffer.DevicePointer,
                bufferSize,
                rwork.DevicePointer,
                devInfo.DevicePointer
            );
            return (
                Lap.CreateMatrix(rows, rows, Lap.CreateCudaTensorSegment(u)),
                Lap.CreateVector(Lap.CreateCudaTensorSegment(s)),
                Lap.CreateMatrix(columns, columns, Lap.CreateCudaTensorSegment(vt))
            );
        }

        /// <inheritdoc />
        public override (IMatrix<float> Left, IMatrix<float> Right) SplitAtColumn(uint columnIndex)
        {
            var size = ColumnCount - columnIndex;
            using var ret1 = Provider.AllocateOwned(RowCount * columnIndex);
            using var ret2 = Provider.AllocateOwned(RowCount * size);
            Provider.SplitRows(Segment.GetDeviceMemoryPtr(), ret1, ret2, RowCount, ColumnCount, columnIndex);
            return (Lap.CreateMatrix(RowCount, columnIndex, Lap.CreateCudaTensorSegment(ret1)), Lap.CreateMatrix(RowCount, size, Lap.CreateCudaTensorSegment(ret2)));
        }

        /// <inheritdoc />
        public override (IMatrix<float> Top, IMatrix<float> Bottom) SplitAtRow(uint rowIndex)
        {
            var size = RowCount - rowIndex;
            using var ret1 = Provider.AllocateOwned(rowIndex * ColumnCount);
            using var ret2 = Provider.AllocateOwned(size * ColumnCount);
            Provider.SplitColumns(Segment.GetDeviceMemoryPtr(), ret1, ret2, RowCount, ColumnCount, rowIndex);
            return (Lap.CreateMatrix(rowIndex, ColumnCount, Lap.CreateCudaTensorSegment(ret1)), Lap.CreateMatrix(size, ColumnCount, Lap.CreateCudaTensorSegment(ret2)));
        }

        /// <inheritdoc />
        public override IMatrix<float> ConcatBelow(IMatrix<float> bottom)
        {
            Debug.Assert(ColumnCount == bottom.ColumnCount);
            var size = RowCount + bottom.RowCount;
            using var ret = Provider.AllocateOwned(checked(size * ColumnCount));
            Provider.ConcatColumns(Segment.GetDeviceMemoryPtr(), bottom.Segment.GetDeviceMemoryPtr(), ret, size, ColumnCount, RowCount, bottom.RowCount);
            return Lap.CreateMatrix(size, ColumnCount, Lap.CreateCudaTensorSegment(ret));
        }

        /// <inheritdoc />
        public override IMatrix<float> ConcatRight(IMatrix<float> right)
        {
            Debug.Assert(RowCount == right.RowCount);
            var size = ColumnCount + right.ColumnCount;
            using var ret = Provider.AllocateOwned(checked(RowCount * size));
            Provider.ConcatRows(Segment.GetDeviceMemoryPtr(), right.Segment.GetDeviceMemoryPtr(), ret, RowCount, size, ColumnCount);
            return Lap.CreateMatrix(RowCount, size, Lap.CreateCudaTensorSegment(ret));
        }
    }
}
