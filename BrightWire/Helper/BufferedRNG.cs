using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace BrightWire.Helper
{
    /// <summary>
    /// Random numbers read from a buffer that is filled a block at a time: a compact form of RTMathLib's RandomNumberGeneratorCrypto
    /// (RYSYRSHARP) with only what drop out draws. Without a seed the buffer is filled from the operating system's cryptographic
    /// generator (System.Security.Cryptography.RandomNumberGenerator) - no two runs draw the same numbers. With a seed
    /// (<see cref="BufferedRNG(ulong, int)"/>, <see cref="Reseed"/>) it is filled by xoshiro256** from that seed and a stream number:
    /// the same seed and stream, the same numbers. Not thread safe: one generator a thread.
    /// </summary>
    public sealed class BufferedRNG
    {
        const ulong Golden = 0x9E3779B97F4A7C15UL;
        readonly byte[] _buffer;
        int _next;
        // xoshiro256** state, when seeded
        ulong _s0, _s1, _s2, _s3;

        /// <summary>
        /// A generator without a seed whose buffer holds <paramref name="bufferSize"/> bytes (an even number: two for each number
        /// drawn), filled when the first number is drawn and again whenever it has been read through
        /// </summary>
        public BufferedRNG(int bufferSize = 65536)
        {
            if (bufferSize < sizeof(ushort) || bufferSize % sizeof(ushort) != 0)
                throw new ArgumentOutOfRangeException(nameof(bufferSize), bufferSize, "an even number of bytes, 2 or more");
            _buffer = new byte[bufferSize];
            _next = bufferSize;
        }

        /// <summary>
        /// A generator that draws the numbers of <paramref name="seed"/> (stream 0, as <see cref="Reseed"/>)
        /// </summary>
        public BufferedRNG(ulong seed, int bufferSize = 65536) : this(bufferSize)
        {
            Reseed(seed);
        }

        /// <summary>
        /// True when the numbers come from a seed (<see cref="Reseed"/>) rather than the operating system's generator
        /// </summary>
        public bool IsSeeded { get; private set; }

        /// <summary>
        /// From now on draws the numbers of <paramref name="seed"/> and <paramref name="stream"/>, the same whenever the two are
        /// the same - a stream a piece of work, so the pieces can be drawn in any order or on any thread. Numbers still in the buffer
        /// are dropped
        /// </summary>
        public void Reseed(ulong seed, ulong stream = 0)
        {
            // the stream is hashed before it meets the seed: neighbouring streams are not shifted copies of each other
            var x = Mix(seed ^ Mix(stream + Golden));
            _s0 = SplitMix(ref x);
            _s1 = SplitMix(ref x);
            _s2 = SplitMix(ref x);
            _s3 = SplitMix(ref x);
            IsSeeded = true;
            _next = _buffer.Length;
        }

        /// <summary>
        /// A random number from 0 to 65535, each as likely as any other: the buffer's next two bytes
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public ushort GetRandomUShort()
        {
            if (_next == _buffer.Length)
                Fill();
            var ret = BitConverter.ToUInt16(_buffer, _next);
            _next += sizeof(ushort);
            return ret;
        }

        /// <summary>
        /// The next <paramref name="count"/> random numbers from 0 to 65535 at once, straight from the buffer (filled anew first when
        /// fewer are left in it): for a loop that compares them a vector at a time. Valid until the generator is next used
        /// </summary>
        public ReadOnlySpan<ushort> GetRandomUShorts(int count)
        {
            var bytes = count * sizeof(ushort);
            if (count < 0 || bytes > _buffer.Length)
                throw new ArgumentOutOfRangeException(nameof(count), count, "0 to the buffer's size / 2");
            if (_buffer.Length - _next < bytes)
                Fill();
            var ret = MemoryMarshal.Cast<byte, ushort>(_buffer.AsSpan(_next, bytes));
            _next += bytes;
            return ret;
        }

        void Fill()
        {
            if (IsSeeded) {
                // eight bytes a draw, the last draw's low bytes for a buffer that is not a whole number of eight
                var words = MemoryMarshal.Cast<byte, ulong>(_buffer.AsSpan());
                for (var i = 0; i < words.Length; i++)
                    words[i] = NextULong();
                var tail = words.Length * sizeof(ulong);
                if (tail < _buffer.Length) {
                    var last = NextULong();
                    for (var i = tail; i < _buffer.Length; i++, last >>= 8)
                        _buffer[i] = (byte)last;
                }
            }
            else
                System.Security.Cryptography.RandomNumberGenerator.Fill(_buffer);
            _next = 0;
        }

        // xoshiro256** (Blackman and Vigna)
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        ulong NextULong()
        {
            var ret = BitOperations.RotateLeft(_s1 * 5, 7) * 9;
            var t = _s1 << 17;
            _s2 ^= _s0;
            _s3 ^= _s1;
            _s1 ^= _s2;
            _s0 ^= _s3;
            _s2 ^= t;
            _s3 = BitOperations.RotateLeft(_s3, 45);
            return ret;
        }

        // SplitMix64, which seeds xoshiro
        static ulong SplitMix(ref ulong x) => Mix(x += Golden);
        static ulong Mix(ulong z)
        {
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
            return z ^ (z >> 31);
        }
    }
}
