using System;
using BrightData.Cuda.CudaToolkit;
using BrightData.Cuda.CudaToolkit.Types;

namespace BrightData.Cuda.Helper
{
    internal unsafe class StreamDeviceMemoryBlock(CuStream stream, uint size) : DeviceMemoryBlockBase(Create(stream, size))
    {
        static CudaDeviceVariable<float> Create(CuStream stream, uint size)
        {
            var ptr = new CuDevicePtr();
            var sizeInBytes = Bytes(size);
            DriverApiNativeMethods.MemoryManagement.cuMemAllocAsync(ref ptr, sizeInBytes, stream).CheckResult();
            return new CudaDeviceVariable<float>(ptr, false, sizeInBytes);
        }

        protected override void OnDispose()
        {
            DriverApiNativeMethods.MemoryManagement.cuMemFreeAsync(DevicePointer, stream).CheckResult();
        }

        // A managed caller can move or reuse its buffer as soon as the copy returns.
        // Keep it pinned until this stream has finished accessing host memory.
        public override void CopyToDevice(float[] source) => CopyToDevice(source.AsSpan(0, (int)Math.Min(Size, source.Length)));

        public override void CopyToDevice(IDeviceMemoryPtr source)
        {
            DriverApiNativeMethods.AsynchronousMemcpyV2.cuMemcpyDtoDAsync_v2(DevicePointer, source.DevicePointer, Bytes(Math.Min(Size, source.Size)), stream).CheckResult();
        }

        public override void CopyToDevice(ReadOnlySpan<float> span, uint targetOffset = 0)
        {
            CheckSpanCopy(Size, targetOffset, span.Length);
            if (span.IsEmpty) return;
            fixed (float* ptr = span)
                CopyToDevice(ptr, 0, targetOffset, (uint)span.Length);
        }

        public override void CopyToDevice(float* ptr, uint sourceOffset, uint targetOffset, uint size)
        {
            if ((ulong)targetOffset + size > Size)
                throw new ArgumentOutOfRangeException(nameof(size));
            if (size == 0) return;
            DriverApiNativeMethods.AsynchronousMemcpyV2.cuMemcpyHtoDAsync_v2(DevicePointer + Bytes(targetOffset), (IntPtr)(ptr + sourceOffset), Bytes(size), stream).CheckResult();
            DriverApiNativeMethods.Streams.cuStreamSynchronize(stream).CheckResult();
        }

        public override void CopyToHost(float[] target) => CopyToHost(new ArraySegment<float>(target));

        public override void CopyToHost(ArraySegment<float> target)
        {
            var count = Math.Min(Size, target.Count);
            if (count == 0) return;
            fixed (float* ptr = target.AsSpan()) {
                DriverApiNativeMethods.AsynchronousMemcpyV2.cuMemcpyDtoHAsync_v2((IntPtr)ptr, DevicePointer, Bytes(count), stream).CheckResult();
                DriverApiNativeMethods.Streams.cuStreamSynchronize(stream).CheckResult();
            }
        }

        public override void Clear()
        {
            DriverApiNativeMethods.MemsetAsync.cuMemsetD8Async(DevicePointer, 0, Bytes(Size), stream).CheckResult();
            //if (Size % 2 == 0)
            //    DriverAPINativeMethods.MemsetAsync.cuMemsetD32Async(DevicePointer, 0, Size / 2, _stream).CheckResult();
            //else
            //    DriverAPINativeMethods.MemsetAsync.cuMemsetD16Async(DevicePointer, 0, Size, _stream).CheckResult();
        }
    }
}
