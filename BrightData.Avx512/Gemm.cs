using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace BrightData.Avx512
{
    /// <summary>
    /// Matrix multiplication on 512 bit vectors, for column-major matrices. Two forms, each reading both matrices where they lie -
    /// no transposed copy is made:
    /// <para>Multiply (A * B and A * B^T): the columns of A are contiguous, so a tile of C (32 rows x 8 columns, sixteen registers)
    /// gathers a column of A times one value of B per step. A is copied 32 rows at a time into a small aligned block first, so the
    /// inner loop reads memory in order.</para>
    /// <para>MultiplyTransposed (A^T * B): the same tiles when C has 32 columns or more, the block of A turned on the way in
    /// (16 x 16 values at a time, with shuffles). For a narrower C every value is a dot product of a column of A with a column of B,
    /// both contiguous, and a tile of 4 x 4 dot products (sixteen registers) is taken in one pass.</para>
    /// Every value of C is added up in the same order whatever the number of threads.
    /// </summary>
    internal static unsafe class Gemm
    {
        /// <summary>Rows of C in a tile (two vectors)</summary>
        const int TileRows = 32;

        /// <summary>Columns of C in a full tile</summary>
        const int TileColumns = 8;

        /// <summary>Steps along the shared dimension per packed block: 32 x 256 floats = 32 KB, inside the first level cache</summary>
        const int Depth = 256;

        /// <summary>Multiply-adds below which the plain loops are used</summary>
        const long SmallWork = 4096;

        /// <summary>Multiply-adds a thread should at least get (about 70 microseconds of work)</summary>
        const long Grain = 1 << 23;

        /// <summary>Fewer columns of C than this and the product is taken column by column, without packing</summary>
        const int NarrowColumns = 4;

        /// <summary>
        /// A^T * B with at least this many columns of C uses the packed tiles (measured 1.4 times as fast as the dot products);
        /// with fewer, turning A into blocks would cost more than it saves
        /// </summary>
        const int PackedTransposeColumns = 32;

        /// <summary>
        /// C = A * B. C: m x n, contiguous columns of m. A: m x k, value (i, p) at a[i + p * lda]. B: k x n, value (p, j) at
        /// b[p * bRowStep + j * bColumnStep] - (1, rows of B) for B as stored, (rows of the stored matrix, 1) for its transpose.
        /// </summary>
        public static void Multiply(float* a, nint lda, float* b, nint bRowStep, nint bColumnStep, float* c, nint m, nint n, nint k, int threads)
        {
            new Span<float>(c, checked((int)(m * n))).Clear();
            if (m == 0 || n == 0 || k == 0)
                return;

            var work = (long)m * n * k;
            if (work <= SmallWork) {
                // C[:, j] += B(p, j) * A[:, p]
                for (nint j = 0; j < n; j++) {
                    for (nint p = 0; p < k; p++)
                        Kernels.Binary(c + j * m, a + p * lda, c + j * m, m, new AddMultipleOp(b[p * bRowStep + j * bColumnStep]));
                }
                return;
            }

            if (n < NarrowColumns) {
                // a product with one to three columns (a matrix times a vector) reads A once: threads take ranges of rows
                var rowTasks = (int)Math.Min(Kernels.TaskCount(work, (int)Grain, threads), (m + 1023) / 1024);
                var rowsPerTask = ((m + rowTasks - 1) / rowTasks + 15) & ~(nint)15;
                Kernels.For(rowTasks, threads, t => {
                    var first = t * rowsPerTask;
                    var last = Math.Min(m, first + rowsPerTask);
                    if (first < last)
                        MultiplyNarrow(a + first, lda, b, bRowStep, bColumnStep, c + first, m, last - first, n, k);
                });
                return;
            }

            // threads take whole slabs of 32 rows
            var slabs = (m + TileRows - 1) / TileRows;
            var tasks = (int)Math.Min(Kernels.TaskCount(work, (int)Grain, threads), slabs);
            var slabsPerTask = (slabs + tasks - 1) / tasks;
            Kernels.For(tasks, threads, t => {
                var first = t * slabsPerTask * TileRows;
                var last = Math.Min(m, first + slabsPerTask * TileRows);
                if (first < last)
                    MultiplyRows(a, lda, false, b, bRowStep, bColumnStep, c, m, n, k, first, last);
            });
        }

        /// <summary>
        /// rows rows of C += A * B for a C of few columns: each column of C gathers four columns of A a pass, 2048 rows at a time so
        /// that the part of C being added to stays in the first level cache. ldc is the distance between the columns of C.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        static void MultiplyNarrow(float* a, nint lda, float* b, nint bRowStep, nint bColumnStep, float* c, nint ldc, nint rows, nint n, nint k)
        {
            const int Chunk = 2048;
            var zero = Vector512<float>.Zero;
            for (nint r0 = 0; r0 < rows; r0 += Chunk) {
                var length = Math.Min(Chunk, rows - r0);
                for (nint j = 0; j < n; j++) {
                    var target = c + r0 + j * ldc;
                    var bColumn = b + j * bColumnStep;
                    nint p = 0;
                    for (; p <= k - 4; p += 4) {
                        float* a0 = a + r0 + p * lda, a1 = a0 + lda, a2 = a1 + lda, a3 = a2 + lda;
                        var b0 = Vector512.Create(bColumn[p * bRowStep]);
                        var b1 = Vector512.Create(bColumn[(p + 1) * bRowStep]);
                        var b2 = Vector512.Create(bColumn[(p + 2) * bRowStep]);
                        var b3 = Vector512.Create(bColumn[(p + 3) * bRowStep]);

                        nint i = 0;
                        for (; i <= length - 16; i += 16) {
                            var sum = Avx512F.FusedMultiplyAdd(Vector512.Load(a0 + i), b0, Vector512.Load(target + i));
                            sum = Avx512F.FusedMultiplyAdd(Vector512.Load(a1 + i), b1, sum);
                            sum = Avx512F.FusedMultiplyAdd(Vector512.Load(a2 + i), b2, sum);
                            Avx512F.FusedMultiplyAdd(Vector512.Load(a3 + i), b3, sum).Store(target + i);
                        }
                        if (i < length) {
                            var mask = Kernels.TailMask(length - i);
                            var sum = Avx512F.FusedMultiplyAdd(Avx512F.MaskLoad(a0 + i, mask, zero), b0, Avx512F.MaskLoad(target + i, mask, zero));
                            sum = Avx512F.FusedMultiplyAdd(Avx512F.MaskLoad(a1 + i, mask, zero), b1, sum);
                            sum = Avx512F.FusedMultiplyAdd(Avx512F.MaskLoad(a2 + i, mask, zero), b2, sum);
                            Avx512F.MaskStore(target + i, mask, Avx512F.FusedMultiplyAdd(Avx512F.MaskLoad(a3 + i, mask, zero), b3, sum));
                        }
                    }
                    for (; p < k; p++)
                        Kernels.Binary(target, a + r0 + p * lda, target, length, new AddMultipleOp(bColumn[p * bRowStep]));
                }
            }
        }

        /// <summary>
        /// Rows first .. last - 1 of C = A * B. A as stored (value (i, p) at a[i + p * lda]) or, when transposedA, the transpose of a
        /// stored matrix with columns of lda (value (i, p) at a[p + i * lda]).
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        static void MultiplyRows(float* a, nint lda, bool transposedA, float* b, nint bRowStep, nint bColumnStep, float* c, nint m, nint n, nint k, nint first, nint last)
        {
            var packed = (float*)NativeMemory.AlignedAlloc(TileRows * Depth * sizeof(float), 64);
            var partial = stackalloc float[TileRows * TileColumns];
            try {
                for (nint p0 = 0; p0 < k; p0 += Depth) {
                    var depth = Math.Min(Depth, k - p0);
                    var bBlock = b + p0 * bRowStep;

                    for (var i = first; i < last; i += TileRows) {
                        var rows = Math.Min(TileRows, last - i);
                        if (transposedA)
                            PackTransposed(a + p0 + i * lda, lda, rows, depth, packed);
                        else
                            Pack(a + i + p0 * lda, lda, rows, depth, packed);

                        if (rows == TileRows) {
                            nint j = 0;
                            for (; j <= n - TileColumns; j += TileColumns)
                                Tile8(packed, depth, bBlock + j * bColumnStep, bRowStep, bColumnStep, c + i + j * m, m);
                            if (j <= n - 4) {
                                Tile4(packed, depth, bBlock + j * bColumnStep, bRowStep, bColumnStep, c + i + j * m, m);
                                j += 4;
                            }
                            for (; j < n; j++)
                                Tile1(packed, depth, bBlock + j * bColumnStep, bRowStep, c + i + j * m);
                        }
                        else {
                            // the last slab has fewer rows: the tile is taken in a scratch block (the packed rows past the end are
                            // zero) and its real rows added to C
                            nint j = 0;
                            while (j < n) {
                                var columns = n - j >= TileColumns ? TileColumns : n - j >= 4 ? 4 : 1;
                                new Span<float>(partial, TileRows * TileColumns).Clear();
                                if (columns == TileColumns)
                                    Tile8(packed, depth, bBlock + j * bColumnStep, bRowStep, bColumnStep, partial, TileRows);
                                else if (columns == 4)
                                    Tile4(packed, depth, bBlock + j * bColumnStep, bRowStep, bColumnStep, partial, TileRows);
                                else
                                    Tile1(packed, depth, bBlock + j * bColumnStep, bRowStep, partial);

                                for (nint jj = 0; jj < columns; jj++) {
                                    var target = c + i + (j + jj) * m;
                                    Kernels.Binary(target, partial + jj * TileRows, target, rows, new AddOp());
                                }
                                j += columns;
                            }
                        }
                    }
                }
            }
            finally {
                NativeMemory.AlignedFree(packed);
            }
        }

        /// <summary>
        /// Copies rows x depth of A (columns lda apart) into consecutive blocks of 32 floats, one per column; rows past the end are zero
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        static void Pack(float* source, nint lda, nint rows, nint depth, float* packed)
        {
            if (rows == TileRows) {
                for (nint p = 0; p < depth; p++) {
                    Vector512.Load(source).StoreAligned(packed);
                    Vector512.Load(source + 16).StoreAligned(packed + 16);
                    source += lda;
                    packed += TileRows;
                }
            }
            else {
                var zero = Vector512<float>.Zero;
                var lower = Kernels.TailMask(Math.Min(rows, 16));
                var upper = Kernels.TailMask(Math.Max(rows - 16, 0));
                for (nint p = 0; p < depth; p++) {
                    Avx512F.MaskLoad(source, lower, zero).StoreAligned(packed);
                    Avx512F.MaskLoad(source + 16, upper, zero).StoreAligned(packed + 16);
                    source += lda;
                    packed += TileRows;
                }
            }
        }

        /// <summary>
        /// The same block for a transposed A: the slab's 32 rows are 32 stored columns (lda apart, contiguous along depth), turned
        /// 16 x 16 values at a time with shuffles. Rows past the end are zero.
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        static void PackTransposed(float* source, nint lda, nint rows, nint depth, float* packed)
        {
            var zero = Vector512<float>.Zero;
            var block = stackalloc Vector512<float>[16];
            for (nint half = 0; half < 2; half++) {
                var columns = Math.Clamp(rows - half * 16, 0, 16);
                var target = packed + half * 16;
                if (columns == 0) {
                    for (nint p = 0; p < depth; p++)
                        zero.StoreAligned(target + p * TileRows);
                    continue;
                }

                var from = source + half * 16 * lda;
                for (nint p = 0; p < depth; p += 16) {
                    var count = Math.Min(16, depth - p);
                    var mask = count == 16 ? Vector512<float>.AllBitsSet : Kernels.TailMask(count);
                    for (nint r = 0; r < 16; r++)
                        block[r] = r < columns ? Avx512F.MaskLoad(from + r * lda + p, mask, zero) : zero;
                    Transpose16(block);
                    for (nint s = 0; s < count; s++)
                        block[s].StoreAligned(target + (p + s) * TileRows);
                }
            }
        }

        /// <summary>
        /// Transposes 16 vectors of 16 floats in place: afterwards vector s holds value s of each of the 16 original vectors.
        /// Pairs within the 128 bit lanes, pairs of pairs, then the lanes themselves: 64 shuffles
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void Transpose16(Vector512<float>* v)
        {
            // t[2g], t[2g + 1]: values (0, 1) and (2, 3) of each lane, of rows 2g and 2g + 1 interleaved
            var t0 = Avx512F.UnpackLow(v[0], v[1]); var t1 = Avx512F.UnpackHigh(v[0], v[1]);
            var t2 = Avx512F.UnpackLow(v[2], v[3]); var t3 = Avx512F.UnpackHigh(v[2], v[3]);
            var t4 = Avx512F.UnpackLow(v[4], v[5]); var t5 = Avx512F.UnpackHigh(v[4], v[5]);
            var t6 = Avx512F.UnpackLow(v[6], v[7]); var t7 = Avx512F.UnpackHigh(v[6], v[7]);
            var t8 = Avx512F.UnpackLow(v[8], v[9]); var t9 = Avx512F.UnpackHigh(v[8], v[9]);
            var t10 = Avx512F.UnpackLow(v[10], v[11]); var t11 = Avx512F.UnpackHigh(v[10], v[11]);
            var t12 = Avx512F.UnpackLow(v[12], v[13]); var t13 = Avx512F.UnpackHigh(v[12], v[13]);
            var t14 = Avx512F.UnpackLow(v[14], v[15]); var t15 = Avx512F.UnpackHigh(v[14], v[15]);

            // u[4g + q]: value q of each lane, of rows 4g .. 4g + 3
            var u0 = Avx512F.Shuffle(t0, t2, 0x44); var u1 = Avx512F.Shuffle(t0, t2, 0xEE);
            var u2 = Avx512F.Shuffle(t1, t3, 0x44); var u3 = Avx512F.Shuffle(t1, t3, 0xEE);
            var u4 = Avx512F.Shuffle(t4, t6, 0x44); var u5 = Avx512F.Shuffle(t4, t6, 0xEE);
            var u6 = Avx512F.Shuffle(t5, t7, 0x44); var u7 = Avx512F.Shuffle(t5, t7, 0xEE);
            var u8 = Avx512F.Shuffle(t8, t10, 0x44); var u9 = Avx512F.Shuffle(t8, t10, 0xEE);
            var u10 = Avx512F.Shuffle(t9, t11, 0x44); var u11 = Avx512F.Shuffle(t9, t11, 0xEE);
            var u12 = Avx512F.Shuffle(t12, t14, 0x44); var u13 = Avx512F.Shuffle(t12, t14, 0xEE);
            var u14 = Avx512F.Shuffle(t13, t15, 0x44); var u15 = Avx512F.Shuffle(t13, t15, 0xEE);

            // per q: lanes (0, 2) and (1, 3) of rows 0-7 and of rows 8-15, then one lane of all 16 rows: value 4 * lane + q
            for (var q = 0; q < 4; q++) {
                Vector512<float> a, b, c, d;
                switch (q) {
                    case 0: a = u0; b = u4; c = u8; d = u12; break;
                    case 1: a = u1; b = u5; c = u9; d = u13; break;
                    case 2: a = u2; b = u6; c = u10; d = u14; break;
                    default: a = u3; b = u7; c = u11; d = u15; break;
                }
                var even = Avx512F.Shuffle4x128(a, b, 0x88);
                var odd = Avx512F.Shuffle4x128(a, b, 0xDD);
                var even2 = Avx512F.Shuffle4x128(c, d, 0x88);
                var odd2 = Avx512F.Shuffle4x128(c, d, 0xDD);
                v[q] = Avx512F.Shuffle4x128(even, even2, 0x88);
                v[8 + q] = Avx512F.Shuffle4x128(even, even2, 0xDD);
                v[4 + q] = Avx512F.Shuffle4x128(odd, odd2, 0x88);
                v[12 + q] = Avx512F.Shuffle4x128(odd, odd2, 0xDD);
            }
        }

        /// <summary>32 x 8 values of C += packed A (depth x 32) * 8 columns of B: sixteen running totals, sixteen multiply-adds a step</summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        static void Tile8(float* pa, nint depth, float* pb, nint bRowStep, nint bColumnStep, float* c, nint ldc)
        {
            float* c1 = c + ldc, c2 = c1 + ldc, c3 = c2 + ldc, c4 = c3 + ldc, c5 = c4 + ldc, c6 = c5 + ldc, c7 = c6 + ldc;
            Vector512<float> s00 = Vector512.Load(c), s01 = Vector512.Load(c + 16);
            Vector512<float> s10 = Vector512.Load(c1), s11 = Vector512.Load(c1 + 16);
            Vector512<float> s20 = Vector512.Load(c2), s21 = Vector512.Load(c2 + 16);
            Vector512<float> s30 = Vector512.Load(c3), s31 = Vector512.Load(c3 + 16);
            Vector512<float> s40 = Vector512.Load(c4), s41 = Vector512.Load(c4 + 16);
            Vector512<float> s50 = Vector512.Load(c5), s51 = Vector512.Load(c5 + 16);
            Vector512<float> s60 = Vector512.Load(c6), s61 = Vector512.Load(c6 + 16);
            Vector512<float> s70 = Vector512.Load(c7), s71 = Vector512.Load(c7 + 16);
            nint b2 = 2 * bColumnStep, b3 = 3 * bColumnStep, b4 = 4 * bColumnStep, b5 = 5 * bColumnStep, b6 = 6 * bColumnStep, b7 = 7 * bColumnStep;

            for (nint p = 0; p < depth; p++) {
                var a0 = Vector512.LoadAligned(pa);
                var a1 = Vector512.LoadAligned(pa + 16);

                var v = Vector512.Create(pb[0]);
                s00 = Avx512F.FusedMultiplyAdd(a0, v, s00);
                s01 = Avx512F.FusedMultiplyAdd(a1, v, s01);
                v = Vector512.Create(pb[bColumnStep]);
                s10 = Avx512F.FusedMultiplyAdd(a0, v, s10);
                s11 = Avx512F.FusedMultiplyAdd(a1, v, s11);
                v = Vector512.Create(pb[b2]);
                s20 = Avx512F.FusedMultiplyAdd(a0, v, s20);
                s21 = Avx512F.FusedMultiplyAdd(a1, v, s21);
                v = Vector512.Create(pb[b3]);
                s30 = Avx512F.FusedMultiplyAdd(a0, v, s30);
                s31 = Avx512F.FusedMultiplyAdd(a1, v, s31);
                v = Vector512.Create(pb[b4]);
                s40 = Avx512F.FusedMultiplyAdd(a0, v, s40);
                s41 = Avx512F.FusedMultiplyAdd(a1, v, s41);
                v = Vector512.Create(pb[b5]);
                s50 = Avx512F.FusedMultiplyAdd(a0, v, s50);
                s51 = Avx512F.FusedMultiplyAdd(a1, v, s51);
                v = Vector512.Create(pb[b6]);
                s60 = Avx512F.FusedMultiplyAdd(a0, v, s60);
                s61 = Avx512F.FusedMultiplyAdd(a1, v, s61);
                v = Vector512.Create(pb[b7]);
                s70 = Avx512F.FusedMultiplyAdd(a0, v, s70);
                s71 = Avx512F.FusedMultiplyAdd(a1, v, s71);

                pa += TileRows;
                pb += bRowStep;
            }

            s00.Store(c); s01.Store(c + 16);
            s10.Store(c1); s11.Store(c1 + 16);
            s20.Store(c2); s21.Store(c2 + 16);
            s30.Store(c3); s31.Store(c3 + 16);
            s40.Store(c4); s41.Store(c4 + 16);
            s50.Store(c5); s51.Store(c5 + 16);
            s60.Store(c6); s61.Store(c6 + 16);
            s70.Store(c7); s71.Store(c7 + 16);
        }

        /// <summary>32 x 4 values of C += packed A * 4 columns of B</summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        static void Tile4(float* pa, nint depth, float* pb, nint bRowStep, nint bColumnStep, float* c, nint ldc)
        {
            float* c1 = c + ldc, c2 = c1 + ldc, c3 = c2 + ldc;
            Vector512<float> s00 = Vector512.Load(c), s01 = Vector512.Load(c + 16);
            Vector512<float> s10 = Vector512.Load(c1), s11 = Vector512.Load(c1 + 16);
            Vector512<float> s20 = Vector512.Load(c2), s21 = Vector512.Load(c2 + 16);
            Vector512<float> s30 = Vector512.Load(c3), s31 = Vector512.Load(c3 + 16);
            nint b2 = 2 * bColumnStep, b3 = 3 * bColumnStep;

            for (nint p = 0; p < depth; p++) {
                var a0 = Vector512.LoadAligned(pa);
                var a1 = Vector512.LoadAligned(pa + 16);

                var v = Vector512.Create(pb[0]);
                s00 = Avx512F.FusedMultiplyAdd(a0, v, s00);
                s01 = Avx512F.FusedMultiplyAdd(a1, v, s01);
                v = Vector512.Create(pb[bColumnStep]);
                s10 = Avx512F.FusedMultiplyAdd(a0, v, s10);
                s11 = Avx512F.FusedMultiplyAdd(a1, v, s11);
                v = Vector512.Create(pb[b2]);
                s20 = Avx512F.FusedMultiplyAdd(a0, v, s20);
                s21 = Avx512F.FusedMultiplyAdd(a1, v, s21);
                v = Vector512.Create(pb[b3]);
                s30 = Avx512F.FusedMultiplyAdd(a0, v, s30);
                s31 = Avx512F.FusedMultiplyAdd(a1, v, s31);

                pa += TileRows;
                pb += bRowStep;
            }

            s00.Store(c); s01.Store(c + 16);
            s10.Store(c1); s11.Store(c1 + 16);
            s20.Store(c2); s21.Store(c2 + 16);
            s30.Store(c3); s31.Store(c3 + 16);
        }

        /// <summary>
        /// 32 x 1 values of C += packed A * one column of B. Four steps at a time into separate totals, so that this narrow tile
        /// keeps eight multiply-adds in flight too
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        static void Tile1(float* pa, nint depth, float* pb, nint bRowStep, float* c)
        {
            Vector512<float> s0 = Vector512.Load(c), s1 = Vector512.Load(c + 16);
            Vector512<float> t0 = Vector512<float>.Zero, t1 = t0, u0 = t0, u1 = t0, w0 = t0, w1 = t0;
            nint b2 = 2 * bRowStep, b3 = 3 * bRowStep;

            nint p = 0;
            for (; p <= depth - 4; p += 4) {
                var v = Vector512.Create(pb[0]);
                s0 = Avx512F.FusedMultiplyAdd(Vector512.LoadAligned(pa), v, s0);
                s1 = Avx512F.FusedMultiplyAdd(Vector512.LoadAligned(pa + 16), v, s1);
                v = Vector512.Create(pb[bRowStep]);
                t0 = Avx512F.FusedMultiplyAdd(Vector512.LoadAligned(pa + 32), v, t0);
                t1 = Avx512F.FusedMultiplyAdd(Vector512.LoadAligned(pa + 48), v, t1);
                v = Vector512.Create(pb[b2]);
                u0 = Avx512F.FusedMultiplyAdd(Vector512.LoadAligned(pa + 64), v, u0);
                u1 = Avx512F.FusedMultiplyAdd(Vector512.LoadAligned(pa + 80), v, u1);
                v = Vector512.Create(pb[b3]);
                w0 = Avx512F.FusedMultiplyAdd(Vector512.LoadAligned(pa + 96), v, w0);
                w1 = Avx512F.FusedMultiplyAdd(Vector512.LoadAligned(pa + 112), v, w1);

                pa += 4 * TileRows;
                pb += 4 * bRowStep;
            }
            for (; p < depth; p++) {
                var v = Vector512.Create(pb[0]);
                s0 = Avx512F.FusedMultiplyAdd(Vector512.LoadAligned(pa), v, s0);
                s1 = Avx512F.FusedMultiplyAdd(Vector512.LoadAligned(pa + 16), v, s1);
                pa += TileRows;
                pb += bRowStep;
            }

            ((s0 + t0) + (u0 + w0)).Store(c);
            ((s1 + t1) + (u1 + w1)).Store(c + 16);
        }

        /// <summary>
        /// C = A^T * B. C: m x n, contiguous columns of m. A: k x m and B: k x n, both with contiguous columns of k.
        /// </summary>
        public static void MultiplyTransposed(float* a, float* b, float* c, nint m, nint n, nint k, int threads)
        {
            new Span<float>(c, checked((int)(m * n))).Clear();
            if (m == 0 || n == 0 || k == 0)
                return;

            var work = (long)m * n * k;
            if (work <= SmallWork) {
                for (nint j = 0; j < n; j++) {
                    for (nint i = 0; i < m; i++)
                        c[i + j * m] = Kernels.Reduce(a + i * k, b + j * k, k, new DotOp());
                }
                return;
            }

            if (n >= PackedTransposeColumns) {
                // wide enough for the packed tiles: 32 columns of A at a time are turned into a block, then as in Multiply
                var slabs = (m + TileRows - 1) / TileRows;
                var slabTasks = (int)Math.Min(Kernels.TaskCount(work, (int)Grain, threads), slabs);
                var slabsPerTask = (slabs + slabTasks - 1) / slabTasks;
                Kernels.For(slabTasks, threads, t => {
                    var first = t * slabsPerTask * TileRows;
                    var last = Math.Min(m, first + slabsPerTask * TileRows);
                    if (first < last)
                        MultiplyRows(a, k, true, b, 1, k, c, m, n, k, first, last);
                });
                return;
            }

            // threads take whole groups of 4 rows of C
            var groups = (m + 3) / 4;
            var tasks = (int)Math.Min(Kernels.TaskCount(work, (int)Grain, threads), groups);
            var groupsPerTask = (groups + tasks - 1) / tasks;
            Kernels.For(tasks, threads, t => {
                var first = t * groupsPerTask * 4;
                var last = Math.Min(m, first + groupsPerTask * 4);
                if (first < last)
                    MultiplyTransposedRows(a, b, c, m, n, k, first, last);
            });
        }

        /// <summary>Rows first .. last - 1 of C = A^T * B</summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        static void MultiplyTransposedRows(float* a, float* b, float* c, nint m, nint n, nint k, nint first, nint last)
        {
            // the shared dimension goes in passes, so that the part of B a pass reads (pass x n floats, about half a megabyte) stays in
            // the second level cache while every group of 4 columns of A goes over it
            var pass = Math.Clamp((131072 / n + 15) & ~(nint)15, 256, 8192);

            for (nint p0 = 0; p0 < k; p0 += pass) {
                var length = Math.Min(pass, k - p0);
                var i = first;
                for (; i <= last - 4; i += 4) {
                    var a0 = a + i * k + p0;
                    nint j = 0;
                    for (; j <= n - 4; j += 4)
                        Dot4x4(a0, b + j * k + p0, k, length, c + i + j * m, m);
                    for (; j < n; j++)
                        Dot4x1(a0, b + j * k + p0, k, length, c + i + j * m);
                }
                for (; i < last; i++) {
                    for (nint j = 0; j < n; j++)
                        c[i + j * m] += Kernels.Reduce(a + i * k + p0, b + j * k + p0, length, new DotOp());
                }
            }
        }

        /// <summary>The sums of four vectors, as four floats</summary>
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static Vector128<float> Sum4(Vector512<float> v0, Vector512<float> v1, Vector512<float> v2, Vector512<float> v3)
        {
            var h0 = v0.GetLower() + v0.GetUpper();
            var h1 = v1.GetLower() + v1.GetUpper();
            var h2 = v2.GetLower() + v2.GetUpper();
            var h3 = v3.GetLower() + v3.GetUpper();
            var q0 = h0.GetLower() + h0.GetUpper();
            var q1 = h1.GetLower() + h1.GetUpper();
            var q2 = h2.GetLower() + h2.GetUpper();
            var q3 = h3.GetLower() + h3.GetUpper();

            // pairs within each, then pairs of pairs: [sum 0, sum 1, sum 2, sum 3]
            return Sse3.HorizontalAdd(Sse3.HorizontalAdd(q0, q1), Sse3.HorizontalAdd(q2, q3));
        }

        /// <summary>
        /// 4 x 4 values of C += the dot products of 4 columns of A (k apart) with 4 columns of B (k apart) over length rows.
        /// Sixteen running totals; the last partial step through a mask
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        static void Dot4x4(float* a0, float* b0, nint k, nint length, float* c, nint ldc)
        {
            float* a1 = a0 + k, a2 = a1 + k, a3 = a2 + k;
            float* b1 = b0 + k, b2 = b1 + k, b3 = b2 + k;
            var zero = Vector512<float>.Zero;
            Vector512<float> s00 = zero, s10 = zero, s20 = zero, s30 = zero;
            Vector512<float> s01 = zero, s11 = zero, s21 = zero, s31 = zero;
            Vector512<float> s02 = zero, s12 = zero, s22 = zero, s32 = zero;
            Vector512<float> s03 = zero, s13 = zero, s23 = zero, s33 = zero;

            nint p = 0;
            for (; p <= length - 16; p += 16) {
                var x0 = Vector512.Load(a0 + p);
                var x1 = Vector512.Load(a1 + p);
                var x2 = Vector512.Load(a2 + p);
                var x3 = Vector512.Load(a3 + p);

                var y = Vector512.Load(b0 + p);
                s00 = Avx512F.FusedMultiplyAdd(x0, y, s00);
                s10 = Avx512F.FusedMultiplyAdd(x1, y, s10);
                s20 = Avx512F.FusedMultiplyAdd(x2, y, s20);
                s30 = Avx512F.FusedMultiplyAdd(x3, y, s30);
                y = Vector512.Load(b1 + p);
                s01 = Avx512F.FusedMultiplyAdd(x0, y, s01);
                s11 = Avx512F.FusedMultiplyAdd(x1, y, s11);
                s21 = Avx512F.FusedMultiplyAdd(x2, y, s21);
                s31 = Avx512F.FusedMultiplyAdd(x3, y, s31);
                y = Vector512.Load(b2 + p);
                s02 = Avx512F.FusedMultiplyAdd(x0, y, s02);
                s12 = Avx512F.FusedMultiplyAdd(x1, y, s12);
                s22 = Avx512F.FusedMultiplyAdd(x2, y, s22);
                s32 = Avx512F.FusedMultiplyAdd(x3, y, s32);
                y = Vector512.Load(b3 + p);
                s03 = Avx512F.FusedMultiplyAdd(x0, y, s03);
                s13 = Avx512F.FusedMultiplyAdd(x1, y, s13);
                s23 = Avx512F.FusedMultiplyAdd(x2, y, s23);
                s33 = Avx512F.FusedMultiplyAdd(x3, y, s33);
            }
            if (p < length) {
                var mask = Kernels.TailMask(length - p);
                var x0 = Avx512F.MaskLoad(a0 + p, mask, zero);
                var x1 = Avx512F.MaskLoad(a1 + p, mask, zero);
                var x2 = Avx512F.MaskLoad(a2 + p, mask, zero);
                var x3 = Avx512F.MaskLoad(a3 + p, mask, zero);

                var y = Avx512F.MaskLoad(b0 + p, mask, zero);
                s00 = Avx512F.FusedMultiplyAdd(x0, y, s00);
                s10 = Avx512F.FusedMultiplyAdd(x1, y, s10);
                s20 = Avx512F.FusedMultiplyAdd(x2, y, s20);
                s30 = Avx512F.FusedMultiplyAdd(x3, y, s30);
                y = Avx512F.MaskLoad(b1 + p, mask, zero);
                s01 = Avx512F.FusedMultiplyAdd(x0, y, s01);
                s11 = Avx512F.FusedMultiplyAdd(x1, y, s11);
                s21 = Avx512F.FusedMultiplyAdd(x2, y, s21);
                s31 = Avx512F.FusedMultiplyAdd(x3, y, s31);
                y = Avx512F.MaskLoad(b2 + p, mask, zero);
                s02 = Avx512F.FusedMultiplyAdd(x0, y, s02);
                s12 = Avx512F.FusedMultiplyAdd(x1, y, s12);
                s22 = Avx512F.FusedMultiplyAdd(x2, y, s22);
                s32 = Avx512F.FusedMultiplyAdd(x3, y, s32);
                y = Avx512F.MaskLoad(b3 + p, mask, zero);
                s03 = Avx512F.FusedMultiplyAdd(x0, y, s03);
                s13 = Avx512F.FusedMultiplyAdd(x1, y, s13);
                s23 = Avx512F.FusedMultiplyAdd(x2, y, s23);
                s33 = Avx512F.FusedMultiplyAdd(x3, y, s33);
            }

            // a column of C holds the four rows next to each other
            (Vector128.Load(c) + Sum4(s00, s10, s20, s30)).Store(c);
            (Vector128.Load(c + ldc) + Sum4(s01, s11, s21, s31)).Store(c + ldc);
            (Vector128.Load(c + 2 * ldc) + Sum4(s02, s12, s22, s32)).Store(c + 2 * ldc);
            (Vector128.Load(c + 3 * ldc) + Sum4(s03, s13, s23, s33)).Store(c + 3 * ldc);
        }

        /// <summary>
        /// 4 x 1 values of C += the dot products of 4 columns of A with one column of B. Two steps at a time into separate totals,
        /// eight multiply-adds in flight
        /// </summary>
        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        static void Dot4x1(float* a0, float* b, nint k, nint length, float* c)
        {
            float* a1 = a0 + k, a2 = a1 + k, a3 = a2 + k;
            var zero = Vector512<float>.Zero;
            Vector512<float> s0 = zero, s1 = zero, s2 = zero, s3 = zero, t0 = zero, t1 = zero, t2 = zero, t3 = zero;

            nint p = 0;
            for (; p <= length - 32; p += 32) {
                var y = Vector512.Load(b + p);
                s0 = Avx512F.FusedMultiplyAdd(Vector512.Load(a0 + p), y, s0);
                s1 = Avx512F.FusedMultiplyAdd(Vector512.Load(a1 + p), y, s1);
                s2 = Avx512F.FusedMultiplyAdd(Vector512.Load(a2 + p), y, s2);
                s3 = Avx512F.FusedMultiplyAdd(Vector512.Load(a3 + p), y, s3);
                y = Vector512.Load(b + p + 16);
                t0 = Avx512F.FusedMultiplyAdd(Vector512.Load(a0 + p + 16), y, t0);
                t1 = Avx512F.FusedMultiplyAdd(Vector512.Load(a1 + p + 16), y, t1);
                t2 = Avx512F.FusedMultiplyAdd(Vector512.Load(a2 + p + 16), y, t2);
                t3 = Avx512F.FusedMultiplyAdd(Vector512.Load(a3 + p + 16), y, t3);
            }
            for (; p < length; p += 16) {
                var left = length - p;
                var mask = left >= 16 ? Vector512<float>.AllBitsSet : Kernels.TailMask(left);
                var y = Avx512F.MaskLoad(b + p, mask, zero);
                s0 = Avx512F.FusedMultiplyAdd(Avx512F.MaskLoad(a0 + p, mask, zero), y, s0);
                s1 = Avx512F.FusedMultiplyAdd(Avx512F.MaskLoad(a1 + p, mask, zero), y, s1);
                s2 = Avx512F.FusedMultiplyAdd(Avx512F.MaskLoad(a2 + p, mask, zero), y, s2);
                s3 = Avx512F.FusedMultiplyAdd(Avx512F.MaskLoad(a3 + p, mask, zero), y, s3);
            }

            (Vector128.Load(c) + Sum4(s0 + t0, s1 + t1, s2 + t2, s3 + t3)).Store(c);
        }
    }
}
