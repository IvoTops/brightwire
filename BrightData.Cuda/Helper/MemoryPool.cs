using System;
using System.Collections.Concurrent;
using BrightData.Cuda.CudaToolkit;
using BrightData.Cuda.CudaToolkit.Types;

namespace BrightData.Cuda.Helper
{
    /// <summary>
    /// Maintains a memory pool for CUDA blocks
    /// </summary>
    public class MemoryPool : IDisposable
    {
        readonly ConcurrentDictionary<ulong, ConcurrentStack<CuDevicePtr>> _memoryPool = new();

        /// <inheritdoc />
        public void Dispose()
        {
            GC.SuppressFinalize(this);
            foreach (var block in _memoryPool.Values) {
                foreach (var ptr in block)
                    DriverApiNativeMethods.MemoryManagement.cuMemFree_v2(ptr);
            }
        }

        /// <summary>
        /// Gets a new or existing CUDA memory block
        /// </summary>
        /// <param name="sizeInBytes">Size in bytes (64 bits: a block can be 4 GiB or more)</param>
        /// <returns></returns>
        /// <exception cref="CudaException"></exception>
        public CuDevicePtr GetPtr(ulong sizeInBytes)
        {
            if (_memoryPool.TryGetValue(sizeInBytes, out var block) && block.TryPop(out var ret))
                return ret;

            ret = new CuDevicePtr();
            var status = DriverApiNativeMethods.MemoryManagement.cuMemAlloc_v2(ref ret, sizeInBytes);
            if (status != CuResult.Success)
                throw new CudaException(status);
            return ret;
        }

        /// <summary>
        /// Gets a new or existing CUDA memory block (the 32 bit signature kept for compiled callers: forwards to the 64 bit one)
        /// </summary>
        /// <param name="sizeInBytes">Size in bytes</param>
        /// <returns></returns>
        /// <exception cref="CudaException"></exception>
        public CuDevicePtr GetPtr(uint sizeInBytes) => GetPtr((ulong)sizeInBytes);

        /// <summary>
        /// Recycles a memory block (for reuse)
        /// </summary>
        /// <param name="sizeInBytes">Size in bytes (64 bits: a block can be 4 GiB or more)</param>
        /// <param name="ptr"></param>
        public void Recycle(ulong sizeInBytes, CuDevicePtr ptr) => GetBlock(sizeInBytes).Push(ptr);

        /// <summary>
        /// Recycles a memory block (the 32 bit signature kept for compiled callers: forwards to the 64 bit one)
        /// </summary>
        /// <param name="sizeInBytes">Size in bytes</param>
        /// <param name="ptr"></param>
        public void Recycle(uint sizeInBytes, CuDevicePtr ptr) => Recycle((ulong)sizeInBytes, ptr);

        ConcurrentStack<CuDevicePtr> GetBlock(ulong sizeInBytes) => _memoryPool.AddOrUpdate(sizeInBytes, _ => new(), (_, existing) => existing);
    }
}
