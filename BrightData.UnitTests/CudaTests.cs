using System;
using System.Linq;
using BrightData.Cuda;
using BrightData.Cuda.CudaToolkit.Types;
using BrightData.Cuda.Helper;
using Xunit;
using BrightData.Helper;
using BrightData.LinearAlgebra.Segments;
using BrightData.UnitTests.Helper;
using AwesomeAssertions;

namespace BrightData.UnitTests
{
    /// <summary>
    /// Floats to bytes in 64 bits: an offset of 2^30 floats is 4 GiB, not 0. Needs no GPU: a view of device memory is only arithmetic
    /// </summary>
    public class CudaByteOffsetTests
    {
        [Fact]
        public void TheBytesOfFloatsDoNotWrapAt4GiB()
        {
            ((ulong)DeviceMemoryBlockBase.Bytes(1_073_741_824)).Should().Be(4UL << 30);
            ((ulong)DeviceMemoryBlockBase.Bytes(uint.MaxValue)).Should().Be(4UL * uint.MaxValue);
            ((ulong)DeviceMemoryBlockBase.Bytes(int.MaxValue)).Should().Be(4UL * int.MaxValue);
            var negative = () => DeviceMemoryBlockBase.Bytes(-1);
            negative.Should().Throw<ArgumentOutOfRangeException>();
        }

        [Fact]
        public void TheMemoryPoolKeepsItsThirtyTwoBitSignatures()
        {
            // compiled callers of the 32 bit methods keep working next to the 64 bit ones
            typeof(MemoryPool).GetMethod(nameof(MemoryPool.GetPtr), [typeof(uint)]).Should().NotBeNull();
            typeof(MemoryPool).GetMethod(nameof(MemoryPool.GetPtr), [typeof(ulong)]).Should().NotBeNull();
            typeof(MemoryPool).GetMethod(nameof(MemoryPool.Recycle), [typeof(uint), typeof(CuDevicePtr)]).Should().NotBeNull();
            typeof(MemoryPool).GetMethod(nameof(MemoryPool.Recycle), [typeof(ulong), typeof(CuDevicePtr)]).Should().NotBeNull();
        }

        [Fact]
        public void EveryCallToTheMemoryPoolUsesItsSixtyFourBitMethods()
        {
            // a SizeT converts to uint as well as to ulong, and C# then picks the uint overload (which throws from 4 GiB on): the
            // compiled calls in the CUDA assembly are read from its IL, every method body of every type, lambdas included
            var assembly = typeof(MemoryPool).Assembly;
            var module = assembly.ManifestModule;
            var found = new System.Collections.Generic.List<System.Reflection.MethodBase>();
            const System.Reflection.BindingFlags all = System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.NonPublic |
                System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.DeclaredOnly;
            foreach (var type in assembly.GetTypes()) {
                if (type == typeof(MemoryPool))
                    continue;
                foreach (var method in type.GetMethods(all).Cast<System.Reflection.MethodBase>().Concat(type.GetConstructors(all))) {
                    var il = method.GetMethodBody()?.GetILAsByteArray();
                    if (il == null)
                        continue;
                    for (var i = 0; i + 4 < il.Length; i++) {
                        // call / callvirt, then a method token of this module
                        if (il[i] != 0x28 && il[i] != 0x6F)
                            continue;
                        var token = BitConverter.ToInt32(il, i + 1);
                        if ((token >> 24) != 0x06)
                            continue;
                        System.Reflection.MethodBase? called;
                        try {
                            called = module.ResolveMethod(token);
                        }
                        catch (ArgumentException) {
                            continue;
                        }
                        if (called?.DeclaringType == typeof(MemoryPool) && called.Name is nameof(MemoryPool.GetPtr) or nameof(MemoryPool.Recycle))
                            found.Add(called);
                    }
                }
            }
            found.Should().Contain(m => m.Name == nameof(MemoryPool.GetPtr));
            found.Should().Contain(m => m.Name == nameof(MemoryPool.Recycle));
            found.Should().OnlyContain(m => m.GetParameters()[0].ParameterType == typeof(ulong));
        }

        [Fact]
        public void AViewTwoToTheThirtyFloatsIntoABlockStartsFourGiBOn()
        {
            const ulong start = 0x10_0000_0000UL;
            var block = new PtrToMemory(null!, new CuDevicePtr(start), DeviceMemoryBlockBase.Bytes(1_500_000_000L));
            block.Size.Should().Be(1_500_000_000u);

            var view = block.Offset(1_073_741_824, 16);
            ((ulong)view.DevicePointer).Should().Be(start + (4UL << 30));
            view.Size.Should().Be(16u);

            var view2 = CudaProvider.Offset(block, 1_073_741_824, 16);
            ((ulong)view2.DevicePointer).Should().Be(start + (4UL << 30));
            view2.Size.Should().Be(16u);
        }
    }

    public class CudaTests : CudaBase
    {
        [CudaFact]
        public void TensorDisposalReleasesOnlyItsOwnReference()
        {
            var matrix = _cuda.CreateMatrix(2, 2, true);
            using var view = matrix.Reshape();
            using (var column = matrix.GetColumn(0))
            using (var columnVector = _cuda.CreateVector(column))
                columnVector.Size.Should().Be(2);

            _cuda.PushScope();
            try {
                matrix.Dispose();
                matrix.Dispose();
            }
            finally { _cuda.PopScope(); }

            Assert.True(view.Segment.IsValid);
            view[0] = 3;
            Assert.Equal(3f, view[0]);
            view.Dispose();
            Assert.False(matrix.Segment.IsValid);
        }

        [CudaFact]
        public void SoftmaxDerivativeRowsRetainTheirOwnStorage()
        {
            using var error = _cuda.CreateMatrix(1, 2, (_, c) => c == 0 ? 1f : -1f);
            using var probabilities = _cuda.CreateSegment(2, 0.5f);
            var derivatives = error.SoftmaxDerivativePerRow([probabilities]);
            using var row = Assert.Single(derivatives);
            Assert.True(row.IsValid);
            row.ToNewArray().Should().Equal(0.5f, -0.5f);
            row.Dispose();
            Assert.False(row.IsValid);
        }

        [CudaFact]
        public unsafe void ScalarDistancesRecycleTheirScratchBlock()
        {
            using var a = _cuda.CreateSegment(128, 1f);
            using var b = _cuda.CreateSegment(128, 2f);
            var provider = _cuda.Provider;
            CuDevicePtr address;
            using (var scratch = provider.Allocate(128))
                address = scratch.DevicePointer;
            var x = a.GetDeviceMemoryPtr();
            var y = b.GetDeviceMemoryPtr();
            for (int i = 0; i < 3; i++) {
                Assert.Equal(128f, provider.ManhattanDistance(x, y, 128));
                Assert.Equal(MathF.Sqrt(128), provider.EuclideanDistance(x, y, 128));
            }
            using var recycled = provider.Allocate(128);
            Assert.Equal(address, recycled.DevicePointer);
        }

        [CudaFact]
        public unsafe void StreamCopiesFinishBeforeReturningHostMemory()
        {
            _cuda.BindThread();
            using var wrapper = new StreamWrapper();
            var stream = wrapper.Stream;
            using var block = _cuda.Provider.Allocate(2, &stream);
            block.CopyToDevice(new float[] { 1, 2, 3 });
            var target = new float[] { 9, 9, 9, 9, 9 };
            block.CopyToHost(new ArraySegment<float>(target, 1, 3));
            Assert.Equal(new float[] { 9, 1, 2, 9, 9 }, target);
        }

        [CudaFact]
        public void RectangularMatrixVectorProductAllocatesOneValuePerRow()
        {
            using var matrix = _cuda.CreateMatrix(2, 3, (r, c) => 1 + r + 2 * c);
            using var vector = _cuda.CreateVector(3, _ => 1f);
            using var product = matrix.Multiply(vector);
            Assert.Equal(new float[] { 9, 12 }, product.Segment.ToNewArray());
        }

        [CudaFact]
        public void DisposingOneProviderWrapperKeepsTheSharedCudaContextAlive()
        {
            var first = _cuda;
            using var second = new CudaLinearAlgebraProvider(_context, first.Provider);
            first.Dispose();
            first.Dispose();
            using var matrix = second.CreateMatrix(2, 2, true);
            matrix[0, 0] = 7f;
            Assert.Equal(7f, matrix[0, 0]);
        }

        [Fact]
        public void ClosedDevicePoolRejectsNewAllocations()
        {
            var pool = new MemoryPool();
            pool.Dispose();
            pool.Dispose();
            Assert.Throws<ObjectDisposedException>(() => pool.GetPtr(64UL));
        }

        [CudaFact]
        public void CopyToWrapperWithStride()
        {
            using var empty = _cuda.CreateSegment(24, true);
            using var ones = _cuda.CreateSegment(8, _ => 1);
            var wrapper = new MutableTensorSegmentWrapper<float>(empty, 0, 3, 8);
            ones.CopyTo(wrapper);
            empty.ToNewArray()[..6].Should().BeEquivalentTo([1, 0, 0, 1, 0, 0]);
        }

        [CudaFact]
        public void CopyFromWritesTheSpanFromTheTargetOffsetOn()
        {
            // as a CPU segment's CopyFrom: the whole span, from the offset on, nothing before or after it touched
            using var segment = _cuda.CreateSegment(12, true);
            segment.CopyFrom(new float[] { 1, 2, 3 }, 4);
            segment.ToNewArray().Should().Equal([0, 0, 0, 0, 1, 2, 3, 0, 0, 0, 0, 0]);
            segment.CopyFrom(new float[] { 5, 6 }, 10);
            segment.ToNewArray().Should().Equal([0, 0, 0, 0, 1, 2, 3, 0, 0, 0, 5, 6]);

            // a part of a block (an offset pointer into it) too
            using var matrix = _cuda.CreateMatrix(4, 3, true);
            using var column = matrix.GetColumn(1);
            column.CopyFrom(new float[] { 7, 8 }, 1);
            matrix.Segment.ToNewArray().Should().Equal([0, 0, 0, 0, 0, 7, 8, 0, 0, 0, 0, 0]);

            // a span that does not fit is refused, not cut short or written beyond the block
            var tooLong = () => segment.CopyFrom(new float[] { 1, 2, 3 }, 10);
            tooLong.Should().Throw<ArgumentException>();
        }

        void FindDistance(DistanceMetric distanceMetric)
        {
            using var gpuSegment = _cuda.CreateSegment(8, _ => _context.NextRandomFloat());
            var gpuSegments = 8.AsRange().Select(_ => _cuda.CreateSegment(8, _ => _context.NextRandomFloat())).ToArray();
            using var gpuDistance = _cuda.FindDistances(gpuSegment, gpuSegments, distanceMetric);

            using var cpuSegment = _cpu.CreateSegment(gpuSegment);
            var cpuSegments = gpuSegments.Select(_cpu.CreateSegment).ToArray();
            using var cpuDistance = _cpu.FindDistances(cpuSegment, gpuSegments, distanceMetric);

            foreach (var (g, c) in gpuDistance.Values.Zip(cpuDistance.Values))
                Math<float>.AreApproximatelyEqual(g, c).Should().BeTrue();

            foreach(var item in cpuSegments)
                item.Dispose();
            foreach(var item in gpuSegments)
                item.Dispose();
        }

        [CudaFact]
        public void FindCosineDistance()
        {
            FindDistance(DistanceMetric.Cosine);
        }

        [CudaFact]
        public void FindEuclideanDistance()
        {
            FindDistance(DistanceMetric.Euclidean);
        }

        [CudaFact]
        public void FindManhattanDistance()
        {
            FindDistance(DistanceMetric.Manhattan);
        }
    }
}
