using System;
using System.IO;
using BrightData.Cuda;

namespace BrightData.UnitTests.Helper
{
    public class CudaBase : CpuBase
    {
        CudaLinearAlgebraProvider? _cudaLinearAlgebraProvider;

        protected CudaLinearAlgebraProvider _cuda => _cudaLinearAlgebraProvider ??= new(
            _context, _context.CreateCudaProvider(Path.Combine(AppContext.BaseDirectory, "cuda", "brightwire.ptx")));

        public override void Dispose()
        {
            GC.SuppressFinalize(this);
            _cudaLinearAlgebraProvider?.Dispose();
            base.Dispose();
        }
    }
}
