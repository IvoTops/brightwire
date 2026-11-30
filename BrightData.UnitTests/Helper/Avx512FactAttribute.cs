using BrightData.Avx512;
using Xunit;

namespace BrightData.UnitTests.Helper
{
    /// <summary>A test that is skipped on a machine without AVX-512</summary>
    public sealed class Avx512FactAttribute : FactAttribute
    {
        public Avx512FactAttribute()
        {
            if (!Avx512LinearAlgebraProvider.IsSupported)
                Skip = "This CPU has no AVX-512.";
        }
    }

    /// <summary>A theory that is skipped on a machine without AVX-512</summary>
    public sealed class Avx512TheoryAttribute : TheoryAttribute
    {
        public Avx512TheoryAttribute()
        {
            if (!Avx512LinearAlgebraProvider.IsSupported)
                Skip = "This CPU has no AVX-512.";
        }
    }
}
