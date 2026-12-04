using System;
using BrightData.Cuda.CudaToolkit;
using BrightData.Cuda.CudaToolkit.Types;

namespace BrightData.Cuda.Helper
{
    sealed class StreamWrapper : IDisposable
    {
        public StreamWrapper()
        {
            var stream = new CuStream();
            DriverApiNativeMethods.Streams.cuStreamCreate(ref stream, CuStreamFlags.Default).CheckResult();
            Stream = stream;
        }
        public CuStream Stream { get; }

        bool _disposed;

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            try { DriverApiNativeMethods.Streams.cuStreamSynchronize(Stream).CheckResult(); }
            finally { DriverApiNativeMethods.Streams.cuStreamDestroy_v2(Stream).CheckResult(); }
        }
    }
}
