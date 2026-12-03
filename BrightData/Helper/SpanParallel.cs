using System;
using System.Threading;
using CommunityToolkit.HighPerformance.Helpers;

namespace BrightData.Helper
{
    /// <summary>
    /// The thread limit of BrightData's span helpers (ExtensionMethods.Span: ZipParallel, MapParallel, TransformParallelIndexed,
    /// Mutate, MutateInPlace, Analyse - the element wise work of the default provider on large spans). They see no provider, so their
    /// limit is one for the whole process, beside each provider's own LinearAlgebraProvider.MaxDegreeOfParallelism: set both
    /// (Ivo 2026-12-02: the default provider's parallel loops "respect the max threads too"). Results do not depend on it.
    /// </summary>
    public static class SpanParallel
    {
        static int _maxDegreeOfParallelism = Environment.ProcessorCount;

        /// <summary>
        /// The most threads one span helper uses, 1 keeping it on the calling thread; the machine's processor count unless set
        /// </summary>
        public static int MaxDegreeOfParallelism
        {
            get => Volatile.Read(ref _maxDegreeOfParallelism);
            set => Volatile.Write(ref _maxDegreeOfParallelism, Math.Max(1, value));
        }

        /// <summary>
        /// action.Invoke(start) .. action.Invoke(end - 1) on <see cref="MaxDegreeOfParallelism"/> threads at most: CommunityToolkit's
        /// ParallelHelper.For makes the smaller of the processor count and the values over minimumActionsPerThread (rounded up) batches,
        /// a thread each at most - so a batch of at least the values over the limit keeps it to the limit
        /// </summary>
        internal static void For<TAction>(int start, int end, in TAction action) where TAction : struct, IAction
        {
            var count = end - start;
            if (count <= 0)
                return;
            var threads = MaxDegreeOfParallelism;
            if (threads <= 1) {
                for (var i = start; i < end; i++)
                    action.Invoke(i);
            }
            else
                ParallelHelper.For(start, end, in action, (count + threads - 1) / threads);
        }
    }
}
