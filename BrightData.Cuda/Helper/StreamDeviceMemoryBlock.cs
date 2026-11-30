using System;
using BrightData.Cuda.CudaToolkit;
using BrightData.Cuda.CudaToolkit.Types;

namespace BrightData.Cuda.Helper
{
    internal unsafe class StreamDeviceMemoryBlock(CuStream stream, uint size, bool isStreamOwner) : DeviceMemoryBlockBase(Create(stream, size))
    {
        static CudaDeviceVariable<float> Create(CuStream stream, uint size)
        {
            var ptr = new CuDevicePtr();
            var sizeInBytes = Bytes(size);
            DriverApiNativeMethods.MemoryManagement.cuMemAllocAsync(ref ptr, sizeInBytes, stream).CheckResult();
            return new CudaDeviceVariable<float>(ptr, false);
        }

        protected override void OnDispose()
        {
            DriverApiNativeMethods.MemoryManagement.cuMemFreeAsync(DevicePointer, stream).CheckResult();
            if(isStreamOwner)
                DriverApiNativeMethods.Streams.cuStreamDestroy_v2(stream).CheckResult();
        }

        public override void CopyToDevice(float[] source)
        {
            fixed (float* ptr = &source[0]) {
                DriverApiNativeMethods.AsynchronousMemcpyV2.cuMemcpyHtoDAsync_v2(DevicePointer, (IntPtr)ptr, Bytes(source.Length), stream).CheckResult();
            }
        }

        public override void CopyToDevice(IDeviceMemoryPtr source)
        {
            DriverApiNativeMethods.AsynchronousMemcpyV2.cuMemcpyDtoDAsync_v2(DevicePointer, source.DevicePointer, Bytes(source.Size), stream).CheckResult();
        }

        public override void CopyToDevice(ReadOnlySpan<float> span, uint targetOffset = 0)
        {
            // the span's own length: Size values would read beyond the span and write beyond this block when targetOffset > 0
            CheckSpanCopy(Size, targetOffset, span.Length);
            if (span.IsEmpty)
                return;
            fixed (float* ptr = span)
            {
                DriverApiNativeMethods.AsynchronousMemcpyV2.cuMemcpyHtoDAsync_v2(DevicePointer + Bytes(targetOffset), (IntPtr)ptr, Bytes(span.Length), stream).CheckResult();
            }
        }

        public override void CopyToDevice(float* ptr, uint sourceOffset, uint targetOffset, uint size)
        {
            DriverApiNativeMethods.AsynchronousMemcpyV2.cuMemcpyHtoDAsync_v2(DevicePointer + Bytes(targetOffset), (IntPtr)(ptr + sourceOffset), Bytes(size), stream).CheckResult();
        }

        public override void CopyToHost(float[] target)
        {
            fixed (float* ptr = &target[0]) {
                DriverApiNativeMethods.AsynchronousMemcpyV2.cuMemcpyDtoHAsync_v2((IntPtr)ptr, DevicePointer, Bytes(target.Length), stream).CheckResult();
            }
        }

        public override void CopyToHost(ArraySegment<float> target)
        {
            fixed (float* p = &target.Array![0]) {
                var ptr = p + target.Offset; // p is a float*: the offset is in floats
                DriverApiNativeMethods.AsynchronousMemcpyV2.cuMemcpyDtoHAsync_v2((IntPtr)ptr, DevicePointer, Bytes(target.Count), stream).CheckResult();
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
