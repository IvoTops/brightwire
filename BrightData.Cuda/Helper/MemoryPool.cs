using System;
using System.Collections.Generic;
using BrightData.Cuda.CudaToolkit;
using BrightData.Cuda.CudaToolkit.Types;

namespace BrightData.Cuda.Helper
{
    /// <summary>
    /// Maintains a memory pool for CUDA blocks
    /// </summary>
    public class MemoryPool : IDisposable
    {
        readonly Dictionary<ulong, Stack<CuDevicePtr>> _memoryPool = new();
        bool _disposed;

        /// <inheritdoc />
        public void Dispose()
        {
            GC.SuppressFinalize(this);
            lock (_memoryPool) {
                if (_disposed) return;
                _disposed = true;
                foreach (var block in _memoryPool.Values)
                    foreach (var ptr in block)
                        DriverApiNativeMethods.MemoryManagement.cuMemFree_v2(ptr);
                _memoryPool.Clear();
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
            lock (_memoryPool) {
                ObjectDisposedException.ThrowIf(_disposed, this);
                if (_memoryPool.TryGetValue(sizeInBytes, out var block) && block.TryPop(out var cached))
                    return cached;
            }

            var ret = new CuDevicePtr();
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
        public void Recycle(ulong sizeInBytes, CuDevicePtr ptr)
        {
            lock (_memoryPool) {
                if (_disposed) {
                    DriverApiNativeMethods.MemoryManagement.cuMemFree_v2(ptr);
                    return;
                }
                if (!_memoryPool.TryGetValue(sizeInBytes, out var block))
                    _memoryPool.Add(sizeInBytes, block = new());
                block.Push(ptr);
            }
        }

        /// <summary>
        /// Recycles a memory block (the 32 bit signature kept for compiled callers: forwards to the 64 bit one)
        /// </summary>
        /// <param name="sizeInBytes">Size in bytes</param>
        /// <param name="ptr"></param>
        public void Recycle(uint sizeInBytes, CuDevicePtr ptr) => Recycle((ulong)sizeInBytes, ptr);

    }
}
