using System;
using System.Buffers;
using System.Collections.Concurrent;
using System.Threading;
using System.IO;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Threading.Tasks;
using BrightData;
using BrightWire.ExecutionGraph.Node.Ensemble;
using BrightWire.Helper;

namespace BrightWire.ExecutionGraph.Node.Filter
{
    /// <summary>
    /// Drop out (inverted) regularisation
    /// https://en.wikipedia.org/wiki/Dropout_(neural_networks)
    /// The mask: two random bytes a value (BufferedRNG), the value dropped when they are under the rate x 65536 (rounded), compared
    /// a vector at a time, and a kept value scaled by 1 / the share actually kept, 65536 / (65536 - that threshold): the signal's
    /// expected size is the same at any rate (until 2026-12-03 1 / (1 - rate) - at 0.99999 a kept share of 1 in 65536 scaled by
    /// 100,000, the expected signal half again too large). A rate over about 0.9999924 rounds to everything dropped; drawn by as many
    /// workers as the provider is held to
    /// (LinearAlgebraProvider.MaxDegreeOfParallelism), each with a generator of its own, in turns of 32,768 values. A training step is ONE pass (Apply, since
    /// 2026-12-02): the input times its factor straight into the output's memory, and a bit a value kept for the backward step, which
    /// is one pass too (MaskTurn) - no float mask the size of the signal is written, read and kept (FillMask / FillTurn make that
    /// mask alone, for checks: the one pass gives the same numbers as the input times it).
    /// The seed: a context made with one (BrightDataContext.IsStochastic false) gives a pass a seed drawn from its random numbers on
    /// the calling thread, and each turn draws from that seed and the turn's number (BufferedRNG.Reseed) - the same seed, the same
    /// mask, on any number of workers. A context without a seed draws from the operating system's generator: a training with drop out
    /// is then not the same twice. (Until 2026-12-02 the context's random numbers drew the mask a value at a time on the calling thread -
    /// half that thread's time in a network of 3 x 512 units; from then to 2026-12-03 there was no seed at all.)
    /// </summary>
    internal class DropOut : NodeBase
    {
        // the backward step: the error times the forward step's factors (0 for a dropped value, the kept factor for the others), read
        // from its bit a value - one pass, no float mask kept between the steps
        class Backpropagation(DropOut source, ushort[] dropped, int count, float kept) : SingleBackpropagationBase<DropOut>(source)
        {
            ushort[]? _dropped = dropped;

            protected override void DisposeMemory(bool isDisposing)
            {
                var bits = Interlocked.Exchange(ref _dropped, null);
                if (bits != null)
                    ArrayPool<ushort>.Shared.Return(bits);
            }

            protected override IGraphData Backpropagate(IGraphData errorSignal, IGraphContext context)
            {
                var bits = _dropped ?? throw new ObjectDisposedException(nameof(Backpropagation));
                var lap = context.GetLinearAlgebraProvider();
                var error = errorSignal.GetMatrix();
                var output = lap.CreateMatrix(error.RowCount, error.ColumnCount, false);
                var (input, inputStart) = ArrayOf(error.Segment);
                var (array, offset, stride) = output.Segment.GetUnderlyingArray();
                if (array != null && stride == 1)
                    MaskAll(input, inputStart, array, (int)offset, count, bits, kept, lap.MaxDegreeOfParallelism);
                else {
                    var values = new float[count];
                    MaskAll(input, inputStart, values, 0, count, bits, kept, lap.MaxDegreeOfParallelism);
                    output.Segment.CopyFrom(values);
                }
                return errorSignal.ReplaceWith(output);
            }
        }

        // a segment's values as an array and where they start: its own memory where it has an array of a piece, a copy otherwise
        static (float[] Array, int Start) ArrayOf(INumericSegment<float> segment)
        {
            var (array, offset, stride) = segment.GetUnderlyingArray();
            return array != null && stride == 1 ? (array, (int)offset) : (segment.ToNewArray(), 0);
        }

        // the generators between passes, a worker taking one for its turn - those of the operating system's numbers and the seeded
        // ones apart; a turn is this many values (their two bytes each are one fill of a generator's buffer)
        static readonly ConcurrentBag<BufferedRNG> Generators = [], SeededGenerators = [];
        const int Chunk = 1 << 15;

        // a worker's generator: a seeded one is set to the pass's seed and the turn's number at each turn (Turn)
        static BufferedRNG TakeGenerator(bool seeded) => (seeded ? SeededGenerators : Generators).TryTake(out var generator)
            ? generator
            : seeded ? new BufferedRNG(0UL, Chunk * sizeof(ushort)) : new BufferedRNG(Chunk * sizeof(ushort));
        static void ReturnGenerator(BufferedRNG generator) => (generator.IsSeeded ? SeededGenerators : Generators).Add(generator);

        // the random numbers of a turn: those of the seed and the turn's number when there is a seed, whichever worker draws them
        static ReadOnlySpan<ushort> Turn(BufferedRNG generator, ulong? seed, int chunk, int length)
        {
            if (seed.HasValue)
                generator.Reseed(seed.Value, (ulong)chunk);
            return generator.GetRandomUShorts(length);
        }

        /// <summary>
        /// How a pass at <paramref name="drop"/> draws: a value is dropped when its 16-bit random number is under
        /// <paramref name="drop"/> x 65536 (rounded), and a kept one multiplied by 1 / the share that threshold keeps,
        /// 65536 / (65536 - under) - not 1 / (1 - drop), which the rounding makes wrong at high rates (at 0.99999 a share of 1 in
        /// 65536 kept, scaled by 100,000). Under is 0 when nothing is dropped (kept 1) and 65536 when everything is (kept 0: no share
        /// kept to scale by) - neither draws. A rate over 1 - 1 / 131072 (about 0.9999924) rounds to everything dropped
        /// </summary>
        internal static (int Under, float Kept) Threshold(float drop)
        {
            if (!(drop < 1f))
                return (65536, 0f);
            if (!(drop > 0f))
                return (0, 1f);
            var under = (int)Math.Min(Math.Round(drop * 65536.0), 65536.0);
            if (under == 0)
                return (0, 1f);
            if (under >= 65536)
                return (65536, 0f);
            return (under, (float)(65536.0 / (65536 - under)));
        }

        static bool Draws(int under) => under > 0 && under < 65536;

        /// <summary>
        /// The seed of a pass at <paramref name="drop"/>: drawn from the context's random numbers when it was made with a seed and the
        /// pass draws at all (not at 0 or 1); null otherwise (the operating system's numbers)
        /// </summary>
        internal static ulong? SeedOf(BrightDataContext context, float drop)
        {
            if (context.IsStochastic || !Draws(Threshold(drop).Under))
                return null;
            var random = context.Random;
            return ((ulong)(uint)random.Next() << 32) | (uint)random.Next();
        }

        float _dropOutPercentage;

        public DropOut(float dropOutPercentage, string? name = null) : base(name)
        {
            _dropOutPercentage = dropOutPercentage;
        }

        /// <summary>
        /// The mask of a pass in mask[start .. start + count]: 0 for a dropped value, 1 / (share kept) for every kept one, so the
        /// signal's expected size is the same with and without drop out (<see cref="Threshold"/>); at 0 nothing is dropped and at 1
        /// everything is, without drawing. A <paramref name="seed"/> gives the mask <see cref="Apply"/> gives with it
        /// </summary>
        internal static void FillMask(float[] mask, int start, int count, float drop, int threads, ulong? seed = null)
        {
            var (under, kept) = Threshold(drop);
            if (!Draws(under)) {
                // all ones, or all zeros (no share kept to scale by)
                Array.Fill(mask, kept, start, count);
                return;
            }
            Parallel.For(0, (count + Chunk - 1) / Chunk, new ParallelOptions { MaxDegreeOfParallelism = Math.Max(1, threads) },
                () => TakeGenerator(seed.HasValue),
                (chunk, _, generator) => {
                    var from = start + chunk * Chunk;
                    var length = Math.Min(start + count, from + Chunk) - from;
                    FillTurn(mask.AsSpan(from, length), Turn(generator, seed, chunk, length), (ushort)under, kept);
                    return generator;
                },
                ReturnGenerator);
        }

        /// <summary>
        /// mask[i] = random[i] &lt; under ? 0 : kept - 32 values a step on AVX-512, 16 on AVX2 (the random numbers widened to 32 bits,
        /// compared with the threshold, the comparison choosing 0 or the kept factor), the values left over one at a time; the same
        /// mask on every path
        /// </summary>
        internal static void FillTurn(Span<float> mask, ReadOnlySpan<ushort> random, ushort under, float kept)
        {
            if (random.Length != mask.Length)
                throw new ArgumentException("a random number for each value of the mask");
            var i = 0;
            ref var r = ref MemoryMarshal.GetReference(random);
            ref var m = ref MemoryMarshal.GetReference(mask);
            if (Vector512.IsHardwareAccelerated) {
                var limit = Vector512.Create((uint)under);
                var keep = Vector512.Create(kept);
                for (; i <= mask.Length - Vector512<ushort>.Count; i += Vector512<ushort>.Count) {
                    var (lower, upper) = Vector512.Widen(Vector512.LoadUnsafe(ref r, (nuint)i));
                    Vector512.ConditionalSelect(Vector512.LessThan(lower, limit).AsSingle(), Vector512<float>.Zero, keep).StoreUnsafe(ref m, (nuint)i);
                    Vector512.ConditionalSelect(Vector512.LessThan(upper, limit).AsSingle(), Vector512<float>.Zero, keep).StoreUnsafe(ref m, (nuint)(i + Vector512<uint>.Count));
                }
            }
            else if (Vector256.IsHardwareAccelerated) {
                var limit = Vector256.Create((uint)under);
                var keep = Vector256.Create(kept);
                for (; i <= mask.Length - Vector256<ushort>.Count; i += Vector256<ushort>.Count) {
                    var (lower, upper) = Vector256.Widen(Vector256.LoadUnsafe(ref r, (nuint)i));
                    Vector256.ConditionalSelect(Vector256.LessThan(lower, limit).AsSingle(), Vector256<float>.Zero, keep).StoreUnsafe(ref m, (nuint)i);
                    Vector256.ConditionalSelect(Vector256.LessThan(upper, limit).AsSingle(), Vector256<float>.Zero, keep).StoreUnsafe(ref m, (nuint)(i + Vector256<uint>.Count));
                }
            }
            for (; i < mask.Length; i++)
                mask[i] = random[i] < under ? 0f : kept;
        }

        /// <summary>
        /// A training step's drop out in ONE pass (2026-12-02; before: a float mask the size of the signal made by
        /// <see cref="FillMask"/>, then the signal times it, the mask kept for the backward step):
        /// output = input x (dropped ? 0 : kept), the random numbers drawn in the turns <see cref="FillMask"/> draws them in, so the
        /// values dropped and the numbers that come out are those of the mask times the input. <paramref name="dropped"/> gets a bit
        /// a value, set for a dropped one: 16 values a ushort, value i in bit i % 16 of ushort i / 16 (at least (count + 15) / 16).
        /// Returns the factor the kept values were multiplied by - 1 / (share kept) (<see cref="Threshold"/>), 1 when nothing is
        /// dropped (as the mask of ones), 0 when everything is.
        /// With a <paramref name="seed"/> the values dropped are those of the seed, on any number of <paramref name="threads"/>
        /// </summary>
        internal static float Apply(float[] input, int inputStart, float[] output, int outputStart, int count, float drop, int threads, ushort[] dropped, ulong? seed = null)
        {
            var (under, kept) = Threshold(drop);
            var groups = (count + 15) / 16;
            if (!Draws(under)) {
                // every value dropped (the input times 0, as the mask of zeros made it: no share kept to scale by), or none
                EnsembleMath.Multiply(input.AsSpan(inputStart, count), kept, output.AsSpan(outputStart, count));
                Array.Fill(dropped, under == 0 ? (ushort)0 : ushort.MaxValue, 0, groups);
                return kept;
            }
            Parallel.For(0, (count + Chunk - 1) / Chunk, new ParallelOptions { MaxDegreeOfParallelism = Math.Max(1, threads) },
                () => TakeGenerator(seed.HasValue),
                (chunk, _, generator) => {
                    var from = chunk * Chunk;
                    var length = Math.Min(count, from + Chunk) - from;
                    ApplyTurn(input.AsSpan(inputStart + from, length), output.AsSpan(outputStart + from, length), Turn(generator, seed, chunk, length),
                        (ushort)under, kept, dropped.AsSpan(from / 16, (length + 15) / 16));
                    return generator;
                },
                ReturnGenerator);
            return kept;
        }

        /// <summary>
        /// A turn of <see cref="Apply"/>: output[i] = (random[i] &lt; under ? 0 : kept) x input[i], and the dropped values' bits -
        /// 32 values a step on AVX-512, 16 on AVX2, the rest one at a time; the same numbers on every path
        /// </summary>
        internal static void ApplyTurn(ReadOnlySpan<float> input, Span<float> output, ReadOnlySpan<ushort> random, ushort under, float kept, Span<ushort> dropped)
        {
            var n = input.Length;
            if (output.Length != n || random.Length != n || dropped.Length < (n + 15) / 16)
                throw new ArgumentException("a random number, an output and a bit for each value");
            var i = 0;
            ref var r = ref MemoryMarshal.GetReference(random);
            ref var x = ref MemoryMarshal.GetReference(input);
            ref var y = ref MemoryMarshal.GetReference(output);
            if (Vector512.IsHardwareAccelerated) {
                var limit = Vector512.Create((uint)under);
                var keep = Vector512.Create(kept);
                for (; i <= n - Vector512<ushort>.Count; i += Vector512<ushort>.Count) {
                    var (lower, upper) = Vector512.Widen(Vector512.LoadUnsafe(ref r, (nuint)i));
                    var lowerDropped = Vector512.LessThan(lower, limit);
                    var upperDropped = Vector512.LessThan(upper, limit);
                    (Vector512.ConditionalSelect(lowerDropped.AsSingle(), Vector512<float>.Zero, keep) * Vector512.LoadUnsafe(ref x, (nuint)i)).StoreUnsafe(ref y, (nuint)i);
                    (Vector512.ConditionalSelect(upperDropped.AsSingle(), Vector512<float>.Zero, keep) * Vector512.LoadUnsafe(ref x, (nuint)(i + 16))).StoreUnsafe(ref y, (nuint)(i + 16));
                    dropped[i >> 4] = (ushort)lowerDropped.ExtractMostSignificantBits();
                    dropped[(i >> 4) + 1] = (ushort)upperDropped.ExtractMostSignificantBits();
                }
            }
            if (Vector256.IsHardwareAccelerated) {
                var limit = Vector256.Create((uint)under);
                var keep = Vector256.Create(kept);
                for (; i <= n - Vector256<ushort>.Count; i += Vector256<ushort>.Count) {
                    var (lower, upper) = Vector256.Widen(Vector256.LoadUnsafe(ref r, (nuint)i));
                    var lowerDropped = Vector256.LessThan(lower, limit);
                    var upperDropped = Vector256.LessThan(upper, limit);
                    (Vector256.ConditionalSelect(lowerDropped.AsSingle(), Vector256<float>.Zero, keep) * Vector256.LoadUnsafe(ref x, (nuint)i)).StoreUnsafe(ref y, (nuint)i);
                    (Vector256.ConditionalSelect(upperDropped.AsSingle(), Vector256<float>.Zero, keep) * Vector256.LoadUnsafe(ref x, (nuint)(i + 8))).StoreUnsafe(ref y, (nuint)(i + 8));
                    dropped[i >> 4] = (ushort)(lowerDropped.ExtractMostSignificantBits() | (upperDropped.ExtractMostSignificantBits() << 8));
                }
            }
            // the rest one at a time (from a multiple of 16: a group's bits start empty)
            for (; i < n; i++) {
                if ((i & 15) == 0)
                    dropped[i >> 4] = 0;
                var isDropped = random[i] < under;
                output[i] = (isDropped ? 0f : kept) * input[i];
                if (isDropped)
                    dropped[i >> 4] |= (ushort)(1 << (i & 15));
            }
        }

        // the backward step over all the values, in turns of Chunk on the provider's threads
        static void MaskAll(float[] input, int inputStart, float[] output, int outputStart, int count, ushort[] dropped, float kept, int threads)
        {
            var turns = (count + Chunk - 1) / Chunk;
            void Turn(int chunk)
            {
                var from = chunk * Chunk;
                var length = Math.Min(count, from + Chunk) - from;
                MaskTurn(input.AsSpan(inputStart + from, length), output.AsSpan(outputStart + from, length), dropped.AsSpan(from / 16, (length + 15) / 16), kept);
            }
            if (threads <= 1 || turns <= 1) {
                for (var chunk = 0; chunk < turns; chunk++)
                    Turn(chunk);
            }
            else
                Parallel.For(0, turns, new ParallelOptions { MaxDegreeOfParallelism = threads }, Turn);
        }

        // the 16 values' bits of a group, one bit a lane
        static readonly Vector512<uint> Lanes512 = Vector512.Create(1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u, 256u, 512u, 1024u, 2048u, 4096u, 8192u, 16384u, 32768u);
        static readonly Vector256<uint> Lanes256 = Vector256.Create(1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u);

        /// <summary>
        /// The backward step of a turn: output[i] = (dropped i ? 0 : kept) x error[i] - 16 values a step on AVX-512, 8 on AVX2, the
        /// rest one at a time; the numbers of the error times the forward step's mask
        /// </summary>
        internal static void MaskTurn(ReadOnlySpan<float> error, Span<float> output, ReadOnlySpan<ushort> dropped, float kept)
        {
            var n = error.Length;
            if (output.Length != n || dropped.Length < (n + 15) / 16)
                throw new ArgumentException("an output and a bit for each value");
            var i = 0;
            ref var e = ref MemoryMarshal.GetReference(error);
            ref var y = ref MemoryMarshal.GetReference(output);
            if (Vector512.IsHardwareAccelerated) {
                var keep = Vector512.Create(kept);
                for (; i <= n - Vector512<float>.Count; i += Vector512<float>.Count) {
                    var isKept = Vector512.Equals(Vector512.Create((uint)dropped[i >> 4]) & Lanes512, Vector512<uint>.Zero);
                    (Vector512.ConditionalSelect(isKept.AsSingle(), keep, Vector512<float>.Zero) * Vector512.LoadUnsafe(ref e, (nuint)i)).StoreUnsafe(ref y, (nuint)i);
                }
            }
            if (Vector256.IsHardwareAccelerated) {
                var keep = Vector256.Create(kept);
                for (; i <= n - Vector256<float>.Count; i += Vector256<float>.Count) {
                    var isKept = Vector256.Equals(Vector256.Create((uint)(dropped[i >> 4] >> (i & 8))) & Lanes256, Vector256<uint>.Zero);
                    (Vector256.ConditionalSelect(isKept.AsSingle(), keep, Vector256<float>.Zero) * Vector256.LoadUnsafe(ref e, (nuint)i)).StoreUnsafe(ref y, (nuint)i);
                }
            }
            for (; i < n; i++)
                output[i] = ((dropped[i >> 4] >> (i & 15)) & 1) != 0 ? 0f * error[i] : kept * error[i];
        }

        public override (NodeBase FromNode, IGraphData Output, Func<IBackpropagate>? BackProp) ForwardSingleStep(IGraphData signal, uint channel, IGraphContext context, NodeBase? source)
        {
            if (context.LearningContext != null) {
                // drop out random neurons during training: one pass (Apply), a bit a value kept for the backward step
                var lap = context.GetLinearAlgebraProvider();
                var matrix = signal.GetMatrix();
                var count = checked((int)((long)matrix.RowCount * matrix.ColumnCount));
                var output = lap.CreateMatrix(matrix.RowCount, matrix.ColumnCount, false);
                var dropped = ArrayPool<ushort>.Shared.Rent(Math.Max(1, (count + 15) / 16));
                var (input, inputStart) = ArrayOf(matrix.Segment);
                var (array, offset, stride) = output.Segment.GetUnderlyingArray();
                var seed = SeedOf(lap.Context, _dropOutPercentage);
                float kept;
                if (array != null && stride == 1)
                    kept = Apply(input, inputStart, array, (int)offset, count, _dropOutPercentage, lap.MaxDegreeOfParallelism, dropped, seed);
                else {
                    var values = new float[count];
                    kept = Apply(input, inputStart, values, 0, count, _dropOutPercentage, lap.MaxDegreeOfParallelism, dropped, seed);
                    output.Segment.CopyFrom(values);
                }
                return (this, signal.ReplaceWith(output), () => new Backpropagation(this, dropped, count, kept));
            }
            return (this, signal, null);
        }

        protected override (string Description, byte[] Data) GetInfo()
        {
            return ("DO", WriteData(WriteTo));
        }

        public override void ReadFrom(GraphFactory factory, BinaryReader reader)
        {
            _dropOutPercentage = reader.ReadSingle();
        }

        public override void WriteTo(BinaryWriter writer)
        {
            writer.Write(_dropOutPercentage);
        }
    }
}
