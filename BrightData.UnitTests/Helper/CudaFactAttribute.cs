using System;
using BrightData.Cuda.CudaToolkit;
using BrightData.Cuda.CudaToolkit.Types;
using Xunit;

namespace BrightData.UnitTests.Helper
{
    public sealed class CudaFactAttribute : FactAttribute
    {
        static readonly Lazy<string?> SkipReason = new(GetSkipReason);

        public CudaFactAttribute() => Skip = SkipReason.Value;

        static string? GetSkipReason()
        {
            try {
                if (CudaContext.GetDeviceCount() > 0)
                    return null;
            }
            catch (DllNotFoundException) {
                return "The CUDA driver is unavailable.";
            }
            catch (CudaException ex) when (ex.CudaError == CuResult.ErrorNoDevice) {
                return "No CUDA device is available.";
            }
            return "No CUDA device is available.";
        }
    }
}
