using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Threading;
using BrightData.Cuda.CudaToolkit;
using BrightData.Cuda.CudaToolkit.Types;
using BrightData.Helper;
using Math = System.Math;

namespace BrightData.Cuda.Helper
{
    /// <inheritdoc />
    internal abstract unsafe class DeviceMemoryBlockBase : IDeviceMemoryPtr
    {
        /// <summary>
        /// CUDA device variable
        /// </summary>
        protected CudaDeviceVariable<float> _data;
        int _disposedFlag = 0;
        int _refCount = 0;

        static long _nextIndex = 0;

#if DEBUG
        const long _badAlloc = -1;
        const long _badDispose = -1;
        static readonly ThreadSafeHashSet<DeviceMemoryBlockBase> AllocatedBlocks = new();
#endif
        /// <summary>
        /// Creates a wrapper from an existing CUDA device block
        /// </summary>
        /// <param name="data"></param>
        protected DeviceMemoryBlockBase(CudaDeviceVariable<float> data)
        {
            _data = data;
            Index = Interlocked.Increment(ref _nextIndex);
#if DEBUG
            AllocatedBlocks.Add(this);
            if (Index == _badAlloc)
                Debugger.Break();
#endif
        }

#if DEBUG
        ~DeviceMemoryBlockBase()
        {
            if (_disposedFlag == 0)
                Debug.WriteLine($"\tMemory Block {Index} was not disposed - {_data.SizeInBytes} bytes leaked in the GPU !!");
        }

        public static void FindLeakedBlocks(HashSet<IDeviceMemoryPtr> exclude)
        {
            var leakedBlocks = new List<DeviceMemoryBlockBase>();
            AllocatedBlocks.ForEach(b => {
                if (!exclude.Contains(b))
                    leakedBlocks.Add(b);
            });
            if(leakedBlocks.Count > 0) {
                Debug.WriteLine($"Found {leakedBlocks.Count:N0} leaked CUDA memory blocks!");
                foreach(var b in leakedBlocks.OrderByDescending(x => x.Index).Take(10))
                    Debug.WriteLine($"Block {b.Index} ({b.IsValid}): {b.Size:N0} bytes");
            }
        }
#endif

        /// <inheritdoc />
        public int AddRef() => Interlocked.Increment(ref _refCount);

        /// <summary>
        /// Block unique index
        /// </summary>
        public long Index { get; }

        /// <inheritdoc />
        public bool IsValid => _disposedFlag == 0;

        /// <summary>
        /// Called when the block has been disposed
        /// </summary>
        protected abstract void OnDispose();

        /// <inheritdoc />
        public int Release()
        {
            var ret = Interlocked.Decrement(ref _refCount);
            if (ret <= 0 && Interlocked.CompareExchange(ref _disposedFlag, 1, 0) == 0) {
                OnDispose();
#if DEBUG
                GC.SuppressFinalize(this);
                if (Index == _badDispose)
                    Debugger.Break();
                AllocatedBlocks.Remove(this);
#endif
            }

            return ret;
        }

        /// <inheritdoc />
        public uint Size => _data.Size;

        /// <inheritdoc />
        public void Dispose() => Release();

        /// <inheritdoc />
        public CudaDeviceVariable<float> DeviceVariable => _data;

        /// <inheritdoc />
        public CuDevicePtr DevicePointer => _data.DevicePointer;

        /// <inheritdoc />
        public virtual void CopyToDevice(float[] source)
        {
            fixed (float* ptr = &source[0]) {
                DriverApiNativeMethods.SynchronousMemcpyV2.cuMemcpyHtoD_v2(DevicePointer, (IntPtr)ptr, Bytes(Math.Min(Size, source.Length))).CheckResult();
            }
            //_data.CopyToDevice(source);
        }

        /// <inheritdoc />
        public virtual void CopyToDevice(IDeviceMemoryPtr source)
        {
            DriverApiNativeMethods.SynchronousMemcpyV2.cuMemcpyDtoD_v2(DevicePointer, source.DevicePointer, Bytes(Math.Min(Size, source.Size))).CheckResult();
            //_data.CopyToDevice(source.DeviceVariable);
        }

        /// <inheritdoc />
        public virtual void CopyToDevice(ReadOnlySpan<float> span, uint targetOffset = 0)
        {
            // the whole span, into this block from targetOffset on (as a CPU segment's CopyFrom does)
            CheckSpanCopy(Size, targetOffset, span.Length);
            if (span.IsEmpty)
                return;
            fixed (float* p = span)
                DriverApiNativeMethods.SynchronousMemcpyV2.cuMemcpyHtoD_v2(DevicePointer + Bytes(targetOffset), (IntPtr)p, Bytes(span.Length)).CheckResult();
        }

        /// <summary>
        /// The bytes of <paramref name="floats"/> floats, worked out in 64 bits: an offset or count of 2^30 floats or more (2^29 for an
        /// int) must not wrap before it reaches CUDA's native size
        /// </summary>
        internal static SizeT Bytes(long floats)
        {
            if (floats < 0)
                throw new ArgumentOutOfRangeException(nameof(floats), floats, "A count of floats cannot be negative");
            return new SizeT(checked((ulong)floats * sizeof(float)));
        }

        /// <summary>
        /// Throws unless <paramref name="count"/> values fit into a block of <paramref name="size"/> values from <paramref name="targetOffset"/> on
        /// </summary>
        internal static void CheckSpanCopy(uint size, uint targetOffset, int count)
        {
            if (targetOffset > size || (ulong)count > size - targetOffset)
                throw new ArgumentException($"Cannot copy {count:N0} values into a block of {size:N0} from offset {targetOffset:N0}");
        }

        /// <inheritdoc />
        public virtual void CopyToDevice(float* ptr, uint sourceOffset, uint targetOffset, uint size)
        {
            DriverApiNativeMethods.SynchronousMemcpyV2.cuMemcpyHtoD_v2(DevicePointer + Bytes(targetOffset), (IntPtr)(ptr + sourceOffset), Bytes(size)).CheckResult();
            //DeviceVariable.CopyToDevice((IntPtr)ptr, sourceOffset, targetOffset, (int)size * sizeof(float));
        }

        /// <inheritdoc />
        public virtual void CopyToHost(float[] target)
        {
            DriverApiNativeMethods.SynchronousMemcpyV2.cuMemcpyDtoH_v2(target, DevicePointer, Bytes(Math.Min(Size, target.Length))).CheckResult();
            //_data.CopyToHost(target);
        }

        /// <inheritdoc />
        public virtual void CopyToHost(ArraySegment<float> target)
        {
            fixed (float* p = &target.Array![0]) {
                var ptr = p + target.Offset; // p is a float*: the offset is in floats
                DriverApiNativeMethods.SynchronousMemcpyV2.cuMemcpyDtoH_v2((IntPtr)ptr, DevicePointer, Bytes(Math.Min(Size, target.Count))).CheckResult();
            }
            //_data.CopyToHost(target.Array!, 0, target.Offset, target.Count * sizeof(float));
        }

        /// <inheritdoc />
        public virtual void Clear()
        {
            DriverApiNativeMethods.Memset.cuMemsetD8_v2(DevicePointer, 0, Bytes(Size)).CheckResult();
            //if(Size % 2 == 0)
            //    DriverAPINativeMethods.Memset.cuMemsetD32_v2(DevicePointer, 0, Size / 2).CheckResult();
            //else
            //    DriverAPINativeMethods.Memset.cuMemsetD16_v2(DevicePointer, 0, Size).CheckResult();
        }

        /// <inheritdoc />
        public IDeviceMemoryPtr Offset(uint offsetInFloats, uint size)
        {
            var offsetPtr = _data.DevicePointer.Pointer + Bytes(offsetInFloats);
            return new PtrToMemory(this, new CuDevicePtr(offsetPtr), Bytes(size));
        }

        /// <inheritdoc />
        public override string ToString()
        {
            var valid = IsValid ? "" : " (invalid)";
            return $"{Index}, {_data.SizeInBytes} bytes {valid}";
        }
    }
}
