using System;
using BrightData.Cuda.CudaToolkit.Types;

namespace BrightData.Cuda.Helper
{
    /// <summary>
    /// A pointer to a block of device memory (the block is owned by another pointer)
    /// </summary>
    internal class PtrToMemory(IDeviceMemoryPtr rootBlock, CuDevicePtr ptr, SizeT size, bool retain = false) : IDeviceMemoryPtr
    {
        readonly CudaDeviceVariable<float> _ptr = new(ptr, false, size);
        IDeviceMemoryPtr? _ownedReference = retain ? Retain(rootBlock) : null;

        static IDeviceMemoryPtr Retain(IDeviceMemoryPtr block)
        {
            block.AddRef();
            return block;
        }

        public void Dispose()
        {
            System.Threading.Interlocked.Exchange(ref _ownedReference, null)?.Release();
        }

        public CudaDeviceVariable<float> DeviceVariable => _ptr;
        public CuDevicePtr DevicePointer => _ptr.DevicePointer;
        public uint Size => _ptr.Size;

        public void CopyToHost(ArraySegment<float> target) => _ptr.CopyToHost(target.Array!, 0, DeviceMemoryBlockBase.Bytes(target.Offset), DeviceMemoryBlockBase.Bytes(target.Count)); // the device variable's offsets are in bytes

        public void Clear()
        {
            _ptr.Memset(0);
        }

        public IDeviceMemoryPtr Offset(uint offsetInFloats, uint size)
        {
            var offsetPtr = _ptr.DevicePointer.Pointer + DeviceMemoryBlockBase.Bytes(offsetInFloats);
            return new PtrToMemory(rootBlock, new CuDevicePtr(offsetPtr), DeviceMemoryBlockBase.Bytes(size));
        }

        public void CopyToDevice(float[] source)
        {
	        _ptr.CopyToDevice(source);
        }

        public void CopyToDevice(IDeviceMemoryPtr source)
        {
	        _ptr.CopyToDevice(source.DeviceVariable);
        }
        public unsafe void CopyToDevice(ReadOnlySpan<float> span, uint targetOffset)
        {
            // the whole span, into this block from targetOffset on (the device variable's offsets are in bytes)
            DeviceMemoryBlockBase.CheckSpanCopy(Size, targetOffset, span.Length);
            if (span.IsEmpty)
                return;
            fixed (float* p = span)
            {
                DeviceVariable.CopyToDevice((IntPtr)p, 0, DeviceMemoryBlockBase.Bytes(targetOffset), DeviceMemoryBlockBase.Bytes(span.Length));
            }
        }

        public unsafe void CopyToDevice(float* ptr, uint sourceOffset, uint targetOffset, uint size)
        {
            // offsets are in floats here and in bytes in the device variable
            DeviceVariable.CopyToDevice((IntPtr)ptr, DeviceMemoryBlockBase.Bytes(sourceOffset), DeviceMemoryBlockBase.Bytes(targetOffset), DeviceMemoryBlockBase.Bytes(size));
        }

        public void CopyToHost(float[] target)
        {
            _ptr.CopyToHost(target);
        }

	    public int AddRef()
        {
            return rootBlock.AddRef();
	    }

	    public int Release()
        {
	        return rootBlock.Release();
        }

        public bool IsValid => rootBlock.IsValid;
    }
}
