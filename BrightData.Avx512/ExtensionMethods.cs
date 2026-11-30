namespace BrightData.Avx512
{
    /// <summary>
    /// AVX-512 extension methods
    /// </summary>
    public static class ExtensionMethods
    {
        /// <summary>
        /// Configures the bright data context to use the AVX-512 linear algebra provider.
        /// Throws <see cref="PlatformNotSupportedException"/> when <see cref="Avx512LinearAlgebraProvider.IsSupported"/> is false.
        /// </summary>
        /// <param name="context"></param>
        /// <returns></returns>
        public static Avx512LinearAlgebraProvider UseAvx512(this BrightDataContext context)
        {
            var ret = new Avx512LinearAlgebraProvider(context);
            var setLinearAlgebraProvider = (ISetLinearAlgebraProvider<float>)context;
            setLinearAlgebraProvider.LinearAlgebraProvider = ret;
            setLinearAlgebraProvider.LinearAlgebraProviderFactory = () => new Avx512LinearAlgebraProvider(context);
            return ret;
        }
    }
}
