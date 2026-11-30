using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace BrightWire.ExecutionGraph.Node.Transformer
{
    /// <summary>
    /// The transformer nodes' own arithmetic on vectors - what is not a matrix product: the softmax of a column and its backward
    /// step, and layer normalisation's passes over the columns. In a profile of a training run (2026-11-30, two blocks on batches
    /// of 649 rows) these were a quarter of the training thread's time, a value at a time.
    /// <para>The softmax takes the widest of three paths: 512 bit vectors, 256 bit vectors, a value at a time. On vectors e^x is a
    /// polynomial after the usual range reduction (x = n ln 2 + r, e^x = 2^n e^r), right to about 1 part in 10 million; a value at
    /// a time it is MathF.Exp. So the paths agree to that, not to the last bit.</para>
    /// <para>Layer normalisation's passes run on <see cref="Vector{T}"/>, the width the runtime picks. Its forward pass gives the
    /// same values to the bit on any path: each value goes through the same steps in the same order, only several at a time.</para>
    /// </summary>
    internal static class TransformerKernels
    {
        public enum Kind
        {
            /// <summary>The widest the machine has</summary>
            Auto,
            /// <summary>A value at a time</summary>
            Scalar,
            /// <summary>256 bit vectors (AVX2)</summary>
            Vector256,
            /// <summary>512 bit vectors (AVX-512)</summary>
            Vector512
        }

        /// <summary>
        /// The path to take: Auto unless a test compares the paths (a wider path than the machine has falls back to the next)
        /// </summary>
        public static Kind Path = Kind.Auto;

        static Kind Current => Path switch {
            Kind.Vector512 when Vector512.IsHardwareAccelerated => Kind.Vector512,
            Kind.Vector512 or Kind.Vector256 when Vector256.IsHardwareAccelerated => Kind.Vector256,
            Kind.Auto => Vector512.IsHardwareAccelerated ? Kind.Vector512 : Vector256.IsHardwareAccelerated ? Kind.Vector256 : Kind.Scalar,
            _ => Kind.Scalar
        };

        // e^x = 2^n e^r with n = round(x / ln 2) and r = x - n ln 2 (ln 2 in two parts, so r keeps its low bits), e^r = 1 + r + r^2 p(r)
        const float LowestExponent = -87.3f, HighestExponent = 88.3f, Log2E = 1.44269504088896341f, Ln2High = 0.693359375f, Ln2Low = -2.12194440e-4f;
        const float P0 = 1.9875691500e-4f, P1 = 1.3981999507e-3f, P2 = 8.3334519073e-3f, P3 = 4.1665795894e-2f, P4 = 1.6666665459e-1f, P5 = 5.0000001201e-1f;

        /// <summary>
        /// e^x of each value. Below -87.3 the result is that of -87.3 (about 1e-38), above 88.3 that of 88.3
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector512<float> Exp(Vector512<float> x)
        {
            x = Vector512.Min(Vector512.Max(x, Vector512.Create(LowestExponent)), Vector512.Create(HighestExponent));
            var n = Vector512.Floor(x * Vector512.Create(Log2E) + Vector512.Create(0.5f));
            var r = x - n * Vector512.Create(Ln2High) - n * Vector512.Create(Ln2Low);
            var p = Vector512.Create(P0);
            p = p * r + Vector512.Create(P1);
            p = p * r + Vector512.Create(P2);
            p = p * r + Vector512.Create(P3);
            p = p * r + Vector512.Create(P4);
            p = p * r + Vector512.Create(P5);
            var y = p * (r * r) + r + Vector512<float>.One;
            return y * Vector512.ShiftLeft(Vector512.ConvertToInt32(n) + Vector512.Create(127), 23).AsSingle();
        }

        /// <inheritdoc cref="Exp(Vector512{float})"/>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector256<float> Exp(Vector256<float> x)
        {
            x = Vector256.Min(Vector256.Max(x, Vector256.Create(LowestExponent)), Vector256.Create(HighestExponent));
            var n = Vector256.Floor(x * Vector256.Create(Log2E) + Vector256.Create(0.5f));
            var r = x - n * Vector256.Create(Ln2High) - n * Vector256.Create(Ln2Low);
            var p = Vector256.Create(P0);
            p = p * r + Vector256.Create(P1);
            p = p * r + Vector256.Create(P2);
            p = p * r + Vector256.Create(P3);
            p = p * r + Vector256.Create(P4);
            p = p * r + Vector256.Create(P5);
            var y = p * (r * r) + r + Vector256<float>.One;
            return y * Vector256.ShiftLeft(Vector256.ConvertToInt32(n) + Vector256.Create(127), 23).AsSingle();
        }

        /// <summary>
        /// The values replaced by their softmax after scaling: e^((x - max) * scale) over the sum of those. The largest value is
        /// taken off first, so no exponent is above 0.
        /// </summary>
        public static void Softmax(Span<float> x, float scale)
        {
            var length = x.Length;
            if (length == 0)
                return;
            ref var start = ref MemoryMarshal.GetReference(x);
            var kind = Current;
            var max = float.NegativeInfinity;
            var sum = 0f;
            var i = 0;

            if (kind == Kind.Vector512) {
                var highest = Vector512.Create(float.NegativeInfinity);
                for (; i <= length - 16; i += 16)
                    highest = Vector512.Max(highest, Vector512.LoadUnsafe(ref start, (nuint)i));
                for (var k = 0; k < 16; k++)
                    max = MathF.Max(max, highest.GetElement(k));
                for (; i < length; i++)
                    max = MathF.Max(max, x[i]);

                var vMax = Vector512.Create(max);
                var vScale = Vector512.Create(scale);
                var total = Vector512<float>.Zero;
                for (i = 0; i <= length - 16; i += 16) {
                    var e = Exp((Vector512.LoadUnsafe(ref start, (nuint)i) - vMax) * vScale);
                    e.StoreUnsafe(ref start, (nuint)i);
                    total += e;
                }
                sum = Vector512.Sum(total);
                if (i < length) {
                    // the values left over: as one more vector from a copy, only they are written back and counted
                    Span<float> rest = stackalloc float[16];
                    rest.Fill(max);
                    x[i..].CopyTo(rest);
                    Exp((Vector512.Create<float>(rest) - vMax) * vScale).CopyTo(rest);
                    for (var k = 0; i < length; i++, k++) {
                        x[i] = rest[k];
                        sum += rest[k];
                    }
                }

                var vInverse = Vector512.Create(1f / sum);
                for (i = 0; i <= length - 16; i += 16)
                    (Vector512.LoadUnsafe(ref start, (nuint)i) * vInverse).StoreUnsafe(ref start, (nuint)i);
            }
            else if (kind == Kind.Vector256) {
                var highest = Vector256.Create(float.NegativeInfinity);
                for (; i <= length - 8; i += 8)
                    highest = Vector256.Max(highest, Vector256.LoadUnsafe(ref start, (nuint)i));
                for (var k = 0; k < 8; k++)
                    max = MathF.Max(max, highest.GetElement(k));
                for (; i < length; i++)
                    max = MathF.Max(max, x[i]);

                var vMax = Vector256.Create(max);
                var vScale = Vector256.Create(scale);
                var total = Vector256<float>.Zero;
                for (i = 0; i <= length - 8; i += 8) {
                    var e = Exp((Vector256.LoadUnsafe(ref start, (nuint)i) - vMax) * vScale);
                    e.StoreUnsafe(ref start, (nuint)i);
                    total += e;
                }
                sum = Vector256.Sum(total);
                if (i < length) {
                    Span<float> rest = stackalloc float[8];
                    rest.Fill(max);
                    x[i..].CopyTo(rest);
                    Exp((Vector256.Create<float>(rest) - vMax) * vScale).CopyTo(rest);
                    for (var k = 0; i < length; i++, k++) {
                        x[i] = rest[k];
                        sum += rest[k];
                    }
                }

                var vInverse = Vector256.Create(1f / sum);
                for (i = 0; i <= length - 8; i += 8)
                    (Vector256.LoadUnsafe(ref start, (nuint)i) * vInverse).StoreUnsafe(ref start, (nuint)i);
            }
            else {
                foreach (var value in x)
                    max = MathF.Max(max, value);
                for (; i < length; i++) {
                    var e = MathF.Exp((x[i] - max) * scale);
                    x[i] = e;
                    sum += e;
                }
                i = 0;
            }

            // what the vectors left (everything, a value at a time)
            var inverse = 1f / sum;
            for (; i < length; i++)
                x[i] *= inverse;
        }

        /// <summary>
        /// The softmax's backward step: <paramref name="error"/> holds the error of the softmax's results and gets the error of
        /// the values it was taken of - softmax * (error - sum of softmax * error) * scale
        /// </summary>
        public static void SoftmaxBackward(ReadOnlySpan<float> softmax, Span<float> error, float scale)
        {
            var length = softmax.Length;
            ref var p = ref MemoryMarshal.GetReference(softmax);
            ref var e = ref MemoryMarshal.GetReference(error);
            var kind = Current;
            var i = 0;
            float dot;

            if (kind == Kind.Vector512) {
                var total = Vector512<float>.Zero;
                for (; i <= length - 16; i += 16)
                    total += Vector512.LoadUnsafe(ref p, (nuint)i) * Vector512.LoadUnsafe(ref e, (nuint)i);
                dot = Vector512.Sum(total);
                for (; i < length; i++)
                    dot += softmax[i] * error[i];

                var vDot = Vector512.Create(dot);
                var vScale = Vector512.Create(scale);
                for (i = 0; i <= length - 16; i += 16)
                    (Vector512.LoadUnsafe(ref p, (nuint)i) * (Vector512.LoadUnsafe(ref e, (nuint)i) - vDot) * vScale).StoreUnsafe(ref e, (nuint)i);
            }
            else if (kind == Kind.Vector256) {
                var total = Vector256<float>.Zero;
                for (; i <= length - 8; i += 8)
                    total += Vector256.LoadUnsafe(ref p, (nuint)i) * Vector256.LoadUnsafe(ref e, (nuint)i);
                dot = Vector256.Sum(total);
                for (; i < length; i++)
                    dot += softmax[i] * error[i];

                var vDot = Vector256.Create(dot);
                var vScale = Vector256.Create(scale);
                for (i = 0; i <= length - 8; i += 8)
                    (Vector256.LoadUnsafe(ref p, (nuint)i) * (Vector256.LoadUnsafe(ref e, (nuint)i) - vDot) * vScale).StoreUnsafe(ref e, (nuint)i);
            }
            else {
                var sum = 0.0;
                for (; i < length; i++)
                    sum += (double)softmax[i] * error[i];
                dot = (float)sum;
                i = 0;
            }

            for (; i < length; i++)
                error[i] = softmax[i] * (error[i] - dot) * scale;
        }

        // ---- layer normalisation's passes: each over one column (the rows' values side by side), on Vector<T> ------------------

        static bool UseVectors => Path != Kind.Scalar && Vector.IsHardwareAccelerated;

        /// <summary>target += source</summary>
        public static void Add(ReadOnlySpan<float> source, Span<float> target)
        {
            var i = 0;
            if (UseVectors) {
                for (; i <= source.Length - Vector<float>.Count; i += Vector<float>.Count)
                    (new Vector<float>(target[i..]) + new Vector<float>(source[i..])).CopyTo(target[i..]);
            }
            for (; i < source.Length; i++)
                target[i] += source[i];
        }

        /// <summary>values /= divisor</summary>
        public static void Divide(Span<float> values, float divisor)
        {
            var i = 0;
            if (UseVectors) {
                var v = new Vector<float>(divisor);
                for (; i <= values.Length - Vector<float>.Count; i += Vector<float>.Count)
                    (new Vector<float>(values[i..]) / v).CopyTo(values[i..]);
            }
            for (; i < values.Length; i++)
                values[i] /= divisor;
        }

        /// <summary>centred = column - mean, and squares += centred squared</summary>
        public static void Centre(ReadOnlySpan<float> column, ReadOnlySpan<float> mean, Span<float> centred, Span<float> squares)
        {
            var i = 0;
            if (UseVectors) {
                for (; i <= column.Length - Vector<float>.Count; i += Vector<float>.Count) {
                    var c = new Vector<float>(column[i..]) - new Vector<float>(mean[i..]);
                    c.CopyTo(centred[i..]);
                    (new Vector<float>(squares[i..]) + c * c).CopyTo(squares[i..]);
                }
            }
            for (; i < column.Length; i++) {
                var c = column[i] - mean[i];
                centred[i] = c;
                squares[i] += c * c;
            }
        }

        /// <summary>inverse = 1 / sqrt(squares / count + epsilon)</summary>
        public static void InverseDeviation(ReadOnlySpan<float> squares, float count, float epsilon, Span<float> inverse)
        {
            var i = 0;
            if (UseVectors) {
                var vCount = new Vector<float>(count);
                var vEpsilon = new Vector<float>(epsilon);
                for (; i <= squares.Length - Vector<float>.Count; i += Vector<float>.Count)
                    (Vector<float>.One / Vector.SquareRoot(new Vector<float>(squares[i..]) / vCount + vEpsilon)).CopyTo(inverse[i..]);
            }
            for (; i < squares.Length; i++)
                inverse[i] = 1f / MathF.Sqrt(squares[i] / count + epsilon);
        }

        /// <summary>centred *= inverse (the normalised value), and result = gain * that + bias</summary>
        public static void Normalise(Span<float> centred, ReadOnlySpan<float> inverse, float gain, float bias, Span<float> result)
        {
            var i = 0;
            if (UseVectors) {
                var vGain = new Vector<float>(gain);
                var vBias = new Vector<float>(bias);
                for (; i <= centred.Length - Vector<float>.Count; i += Vector<float>.Count) {
                    var v = new Vector<float>(centred[i..]) * new Vector<float>(inverse[i..]);
                    v.CopyTo(centred[i..]);
                    (vGain * v + vBias).CopyTo(result[i..]);
                }
            }
            for (; i < centred.Length; i++) {
                var v = centred[i] * inverse[i];
                centred[i] = v;
                result[i] = gain * v + bias;
            }
        }

        /// <summary>
        /// A column of the backward pass: scaled = error * gain is written to <paramref name="scaled"/> and added to
        /// <paramref name="mean"/>, scaled * normalised is added to <paramref name="meanTimesValue"/>; returns the column's sum of
        /// error * normalised and of error (both added up in double precision)
        /// </summary>
        public static (double ErrorTimesValue, double Error) BackwardColumn(ReadOnlySpan<float> error, ReadOnlySpan<float> normalised, float gain, Span<float> scaled, Span<float> mean, Span<float> meanTimesValue)
        {
            double errorTimesValue = 0, errorSum = 0;
            var i = 0;
            if (UseVectors) {
                var vGain = new Vector<float>(gain);
                Vector<double> timesValue = Vector<double>.Zero, sum = Vector<double>.Zero;
                for (; i <= error.Length - Vector<float>.Count; i += Vector<float>.Count) {
                    var e = new Vector<float>(error[i..]);
                    var h = new Vector<float>(normalised[i..]);
                    Vector.Widen(e, out var eLow, out var eHigh);
                    Vector.Widen(h, out var hLow, out var hHigh);
                    timesValue += eLow * hLow + eHigh * hHigh;
                    sum += eLow + eHigh;
                    var s = e * vGain;
                    s.CopyTo(scaled[i..]);
                    (new Vector<float>(mean[i..]) + s).CopyTo(mean[i..]);
                    (new Vector<float>(meanTimesValue[i..]) + s * h).CopyTo(meanTimesValue[i..]);
                }
                errorTimesValue = Vector.Sum(timesValue);
                errorSum = Vector.Sum(sum);
            }
            for (; i < error.Length; i++) {
                var value = error[i];
                errorTimesValue += (double)value * normalised[i];
                errorSum += value;
                var s = value * gain;
                scaled[i] = s;
                mean[i] += s;
                meanTimesValue[i] += s * normalised[i];
            }
            return (errorTimesValue, errorSum);
        }

        /// <summary>scaled = inverse * (scaled - mean - normalised * meanTimesValue)</summary>
        public static void BackwardFinish(Span<float> scaled, ReadOnlySpan<float> normalised, ReadOnlySpan<float> inverse, ReadOnlySpan<float> mean, ReadOnlySpan<float> meanTimesValue)
        {
            var i = 0;
            if (UseVectors) {
                for (; i <= scaled.Length - Vector<float>.Count; i += Vector<float>.Count)
                    (new Vector<float>(inverse[i..]) * (new Vector<float>(scaled[i..]) - new Vector<float>(mean[i..]) - new Vector<float>(normalised[i..]) * new Vector<float>(meanTimesValue[i..]))).CopyTo(scaled[i..]);
            }
            for (; i < scaled.Length; i++)
                scaled[i] = inverse[i] * (scaled[i] - mean[i] - normalised[i] * meanTimesValue[i]);
        }
    }
}
