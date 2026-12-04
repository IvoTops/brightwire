// Standalone kernels for column-major tensors. Build with nvcc -ptx -arch=compute_75
// transformer.cu -o transformer.ptx (no fast-math, to match the FP32 reference). Without Visual Studio's C++
// compiler (nvcc needs cl.exe) NVRTC with --gpu-architecture=compute_75 gives the same PTX.
// Reductions use exactly 128 lanes and one block per independent output.
__device__ float reduce128(float value, bool maximum = false)
{
    __shared__ float scratch[128];
    scratch[threadIdx.x] = value;
    __syncthreads();
    for (int step = 64; step; step /= 2) {
        if (threadIdx.x < step) {
            float other = scratch[threadIdx.x + step];
            scratch[threadIdx.x] = maximum ? fmaxf(scratch[threadIdx.x], other) : scratch[threadIdx.x] + other;
        }
        __syncthreads();
    }
    float result = scratch[0];
    __syncthreads();
    return result;
}

extern "C" {

// Heads and groups have independent strides in a channel matrix. Describe each
// GEMM on the device so cuBLAS can dispatch the whole product in one batch.
__global__ void AttentionPointers(float** pointers, int groups, int count,
    float* a, int ag, int ah, float* b, int bg, int bh, float* c, int cg, int ch)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int head = i / groups, group = i % groups;
    pointers[i] = a + (long long)head * ah + (long long)group * ag;
    pointers[count + i] = b + (long long)head * bh + (long long)group * bg;
    pointers[2 * count + i] = c + (long long)head * ch + (long long)group * cg;
}

__global__ void RowBlocks(const float* src, float* dst, int srcRows, int dstRows,
    int firstSrc, int srcStep, int firstDst, int dstStep, int length, int blocks, int size, int add)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    int col = i / (length * blocks), block = (i / length) % blocks, row = i % length;
    float value = src[col * srcRows + firstSrc + block * srcStep + row];
    int target = col * dstRows + firstDst + block * dstStep + row;
    dst[target] = add ? dst[target] + value : value;
}

__global__ void Gelu(const float* x, const float* dy, float* output, int size)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    float v = x[i], cdf = 0.5f * erfcf(-0.7071067812f * v);
    output[i] = dy ? dy[i] * (cdf + v * 0.39894228f * expf(-0.5f * v * v)) : v * cdf;
}

__global__ void Rotary(const float* x, const float* freq, float* output, int rows, int pairs, int size, int positions, int dir)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size / 2) return;
    int r = i % rows, f = (i / rows) % pairs, a = ((i / rows / pairs) * 2 * pairs + f) * rows + r, b = a + pairs * rows;
    float s, c;
    sincosf(dir * (r % positions) * freq[f], &s, &c);
    output[a] = x[a] * c - x[b] * s;
    output[b] = x[a] * s + x[b] * c;
}

__global__ void Rms(const float* x, const float* gain, float* inv, float* output, int rows, int width, int groups)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * groups) return;
    int group = i / rows, start = group * width * rows + i % rows;
    float sum = 0;
    for (int j = 0; j < width; j++) sum += x[start + j * rows] * x[start + j * rows];
    float scale = inv[i] = rsqrtf(sum / width + (gain ? 1.1920929e-7f : 1e-6f));
    for (int j = 0; j < width; j++)
        output[start + j * rows] = x[start + j * rows] * scale * (gain ? gain[group * width + j] : 1);
}

__global__ void RmsBack(const float* x, const float* gain, const float* inv, const float* dy, float* dx, int rows, int width, int groups)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * groups) return;
    int group = i / rows, start = group * width * rows + i % rows;
    float scale = inv[i], dot = 0;
    for (int j = 0; j < width; j++) {
        int p = start + j * rows;
        dot += dy[p] * (gain ? gain[group * width + j] : 1) * (x[p] * scale);
    }
    for (int j = 0; j < width; j++) {
        int p = start + j * rows;
        dx[p] = scale * (dy[p] * (gain ? gain[group * width + j] : 1) - x[p] * scale * (dot / width));
    }
}

__global__ void RmsGain(const float* x, const float* inv, const float* dy, float* dg, int rows, int width)
{
    int col = blockIdx.x;
    float sum = 0;
    for (int r = threadIdx.x; r < rows; r += blockDim.x)
        sum += dy[col * rows + r] * x[col * rows + r] * inv[col / width * rows + r];
    sum = reduce128(sum);
    if (!threadIdx.x) dg[col] = sum;
}

__global__ void ScaleHeads(const float* x, const float* scale, const float* gate, const float* dy, float* result,
    float* dg, int rows, int heads, int width, float length)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * width * heads) return;
    int h = i / rows / width, g = (i % (rows * width)) * heads + h;
    float t = gate ? tanhf(gate[g]) : 0;
    float factor = scale[h] * length;
    result[i] = (dy ? dy[i] : x[i]) * factor * (1 + t);
    if (dg) dg[g] = dy[i] * x[i] * factor * (1 - t * t);
}

__global__ void HeadScaleGrad(const float* x, const float* gate, const float* dy, float* da,
    int rows, int heads, int width, float length)
{
    int h = blockIdx.x, size = rows * width;
    float sum = 0;
    for (int j = threadIdx.x; j < size; j += blockDim.x) {
        int i = h * size + j;
        sum += dy[i] * x[i] * length * (1 + (gate ? tanhf(gate[j * heads + h]) : 0));
    }
    sum = reduce128(sum);
    if (!threadIdx.x) da[h] = sum;
}

__global__ void Fourier(const float* x, const float* freq, float* result, int rows, int group)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * 32) sincosf(x[i % rows] * freq[group * 32 + i / rows], result + i, result + i + 32 * rows);
}

__global__ void FourierBack(const float* x, const float* y, const float* dy, float* df, int rows, int group)
{
    int f = blockIdx.x;
    float sum = 0;
    for (int r = threadIdx.x; r < rows; r += blockDim.x) {
        int a = f * rows + r, b = a + 32 * rows;
        sum += x[r] * (dy[a] * y[b] - dy[b] * y[a]);
    }
    sum = reduce128(sum);
    if (!threadIdx.x) df[group * 32 + f] = sum;
}

// Each consecutive column is one query's scores over its own group of keys.
__global__ void AttentionSoftmax(float* scores, const float* probabilities, int rows, float scale)
{
    int start = blockIdx.x * rows;
    if (probabilities) {
        float dot = 0;
        for (int i = threadIdx.x; i < rows; i += blockDim.x) dot += scores[start+i] * probabilities[start+i];
        dot = reduce128(dot);
        for (int i = threadIdx.x; i < rows; i += blockDim.x)
            scores[start+i] = (scores[start+i] - dot) * probabilities[start+i] * scale;
    } else {
        float maximum = -__int_as_float(0x7f800000);
        for (int i = threadIdx.x; i < rows; i += blockDim.x) maximum = fmaxf(maximum, scores[start+i]);
        maximum = reduce128(maximum, true);
        float sum = 0;
        for (int i = threadIdx.x; i < rows; i += blockDim.x) {
            float v = expf((scores[start+i] - maximum) * scale);
            scores[start+i] = v;
            sum += v;
        }
        sum = reduce128(sum);
        for (int i = threadIdx.x; i < rows; i += blockDim.x) scores[start+i] /= sum;
    }
}

}

// ---- KumoTablePredictor on the device: the feature maps, each estimator's quantile sort, the trimmed mean over estimators ----
// The double math follows KumoScaling / KumoTablePredictor step by step: where the C# fuses a multiply-add
// (Math.FusedMultiplyAdd) fma here, everywhere else round-to-nearest intrinsics, so that nothing else is fused (.NET's JIT
// never fuses on its own). The results then match the CPU code's to the bit wherever log, log1p, expm1 and hypot round as
// .NET's do.
#define KMUL __dmul_rn
#define KADD __dadd_rn
#define KSUB __dsub_rn
#define KDIV __ddiv_rn

// Math.Clamp: a NaN passes through (fmin / fmax would drop it)
__device__ double KumoClamp(double v, double low, double high) { return v < low ? low : v > high ? high : v; }

// KumoScaling.Lerp: torch.lerp's form from the nearer end, multiply-adds fused as Math.FusedMultiplyAdd fuses them
__device__ double KumoLerp(double a, double b, double w)
{
    return fabs(w) < 0.5 ? fma(w, KSUB(b, a), a) : fma(KSUB(a, b), KSUB(1.0, w), b);
}

// KumoScaling.Horner: c[0] x^n + ... + c[n], fused
__device__ double KumoHorner(double x, const double* c, int n)
{
    double v = c[0];
    for (int i = 1; i <= n; i++) v = fma(v, x, c[i]);
    return v;
}

// AS241's coefficients (KumoScaling), the highest power first
__constant__ double KumoAs241[6][8] = {
    { 2509.0809287301226727, 33430.575583588128105, 67265.770927008700853, 45921.953931549871457,
      13731.693765509461125, 1971.5909503065514427, 133.14166789178437745, 3.387132872796366608 },
    { 5226.495278852545925, 28729.085735721942674, 39307.89580009271061, 21213.794301586595867,
      5394.1960214247511077, 687.1870074920579083, 42.313330701600911252, 1.0 },
    { 7.7454501427834140764e-4, 0.0227238449892691845833, 0.24178072517745061177, 1.27045825245236838258,
      3.64784832476320460504, 5.7694972214606914055, 4.6303378461565452959, 1.42343711074968357734 },
    { 1.05075007164441684324e-9, 5.475938084995344946e-4, 0.0151986665636164571966, 0.14810397642748007459,
      0.68976733498510000455, 1.6763848301838038494, 2.05319162663775882187, 1.0 },
    { 2.01033439929228813265e-7, 2.71155556874348757815e-5, 0.0012426609473880784386, 0.026532189526576123093,
      0.29656057182850489123, 1.7848265399172913358, 5.4637849111641143699, 6.6579046435011037772 },
    { 2.04426310338993978564e-15, 1.4215117583164458887e-7, 1.8463183175100546818e-5, 7.868691311456132591e-4,
      0.0148753612908506148525, 0.13692988092273580531, 0.59983220655588793769, 1.0 } };

// KumoScaling.NormalQuantile: Wichura's AS241
__device__ double KumoNormalQuantile(double p)
{
    double q = KSUB(p, 0.5);
    if (fabs(q) <= 0.425) {
        double r = fma(-q, q, 0.180625);
        return KDIV(KMUL(q, KumoHorner(r, KumoAs241[0], 7)), KumoHorner(r, KumoAs241[1], 7));
    }
    double s = sqrt(-log(q < 0 ? p : KSUB(1.0, p))), value;
    if (s <= 5) {
        s = KSUB(s, 1.6);
        value = KDIV(KumoHorner(s, KumoAs241[2], 7), KumoHorner(s, KumoAs241[3], 7));
    }
    else {
        s = KSUB(s, 5.0);
        value = KDIV(KumoHorner(s, KumoAs241[4], 7), KumoHorner(s, KumoAs241[5], 7));
    }
    return q < 0 ? -value : value;
}

// Array.Sort's order of floats: NaN first, then ascending
__device__ bool KumoBefore(float a, float b) { return isnan(a) ? !isnan(b) : !isnan(b) && a < b; }

extern "C" {

// Every query cell through its estimator's fitted column map (KumoScaling.FitMap) times the feature's sign, as
// KumoTablePredictor.Transform: columns are the query's table columns, column-major (rows apart); params has 16 doubles a
// feature [column, kind, mean, std, low, high, sign, a, b, c, knot offset, knot count] and the rank maps' knots and
// probabilities after them; output is row-major, features apart. Kinds: 0 scale only, 1 identity, 2 constant power,
// 3 power (a lambda, b mean, c std), 4 robust (a median, b scale), 5 rank.
__global__ void KumoMap(const double* columns, int rows, const double* params, int features, float* output)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * features) return;
    int j = i / rows, r = i % rows;
    const double* f = params + 16 * j;
    double x = columns[(long long)f[0] * rows + r];
    int kind = (int)f[1];
    double s = KumoClamp(KDIV(KSUB(x, f[2]), KADD(f[3], 1e-6)), -100, 100), value;
    if (kind == 0) value = s;
    else if (isnan(x)) value = x;
    else {
        double v, a = f[7], b = f[8], c = f[9];
        if (kind == 1) v = s;
        else if (kind == 2) v = KSUB(s, a);
        else if (kind == 3) {
            double exponent = s < 0 ? KSUB(2.0, a) : a, lg = log1p(fabs(s));
            double t = copysign(fabs(exponent) < 1e-12 ? lg : KDIV(expm1(KMUL(exponent, lg)), exponent), s);
            v = KumoClamp(KDIV(KSUB(t, b), c == 0 ? 1.0 : c), -1e150, 1e150);
        }
        else if (kind == 4) {
            double z = KDIV(KSUB(s, a), b == 0 ? 1.0 : b);
            v = KDIV(z, hypot(1.0, KDIV(z, 3.0)));
        }
        else {
            // Array.BinarySearch over the distinct knots: an exact knot, else the insertion point
            int count = (int)f[11];
            const double* knots = params + (long long)f[10];
            const double* p = knots + count;
            int low = 0, high = count - 1, found = -1;
            while (low <= high) {
                int mid = low + ((high - low) >> 1);
                if (knots[mid] == s) { found = mid; break; }
                if (knots[mid] < s) low = mid + 1;
                else high = mid - 1;
            }
            if (found >= 0) v = KumoNormalQuantile(p[found]);
            else if (low == 0 || low == count) v = KumoNormalQuantile(low == 0 ? p[0] : p[count - 1]);
            else {
                double t = KDIV(KSUB(s, knots[low - 1]), KSUB(knots[low], knots[low - 1]));
                v = KumoNormalQuantile(KumoLerp(p[low - 1], p[low], t));
            }
        }
        double tail = log1p(fabs(v));
        value = KumoClamp(v, KSUB(f[4], tail), KADD(f[5], tail));
    }
    output[(long long)r * features + j] = (float)KMUL(f[6], value);
}

// One block a row: the row's quantiles from a column-major head output (rows apart), negated when asked, sorted as
// Array.Sort sorts them (a bitonic sort of 1024, padded with +infinity) and written to dest row after row (quantiles <= 1024)
__global__ void KumoSortRows(const float* output, int rows, int quantiles, int negate, float* dest)
{
    __shared__ float values[1024];
    int r = blockIdx.x;
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
        float v = i < quantiles ? output[(long long)i * rows + r] : __int_as_float(0x7f800000);
        values[i] = negate && i < quantiles ? -v : v;
    }
    __syncthreads();
    for (int k = 2; k <= 1024; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
                int l = i ^ j;
                if (l > i) {
                    float a = values[i], b = values[l];
                    if ((i & k) == 0 ? KumoBefore(b, a) : KumoBefore(a, b)) {
                        values[i] = b;
                        values[l] = a;
                    }
                }
            }
            __syncthreads();
        }
    for (int i = threadIdx.x; i < quantiles; i += blockDim.x) dest[(long long)r * quantiles + i] = values[i];
}

// Each (row, quantile) over the estimators (sorted: members blocks of rows x quantiles): the estimators' values sorted, the
// trim lowest and highest left out, the rest summed in double in that order and scaled back, mean + std * (sum / kept)
__global__ void KumoTrimmedMean(const float* sorted, int rows, int quantiles, int members, int trim, double mean, double std, double* result)
{
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x, size = (long long)rows * quantiles;
    if (i >= size) return;
    float v[64];
    for (int e = 0; e < members; e++) {
        float x = sorted[e * size + i];
        int k = e;
        while (k > 0 && KumoBefore(x, v[k - 1])) {
            v[k] = v[k - 1];
            k--;
        }
        v[k] = x;
    }
    double sum = 0;
    for (int e = trim; e < members - trim; e++) sum = KADD(sum, (double)v[e]);
    result[i] = KADD(mean, KMUL(std, KDIV(sum, (double)(members - 2 * trim))));
}

// KumoTabularSmall's query cell tokens as the input of ONE product (instead of per group a Fourier, a product, a bias, a mask and
// an add, then the missing flags' product): a column-major cells x width matrix, per cell the three groups' Fourier features (as
// Fourier computes them) in the block of the group's type and zeros in the other type's block, the three missing flags, then per
// type present the number of the cell's groups of that type (the bias rows). source is cells x 6 column-major: the groups' values
// (missing ones already the column mean), then their flags (1 missing, 2 categorical). A block offset of -1: no column of that type.
__global__ void KumoCellInputs(const float* source, int cells, const float* numericFreq, const float* categoryFreq,
    int numericBlock, int categoryBlock, int missingColumn, int width, float* input)
{
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= (long long)cells * width) return;
    int cell = (int)(i % cells), k = (int)(i / cells);
    float result = 0;
    if (k >= missingColumn) {
        int j = k - missingColumn;
        if (j < 3) result = ((int)source[(3 + j) * cells + cell] & 1) ? 1.f : 0.f;
        else {
            int categorical = 0;
            for (int g = 0; g < 3; g++) categorical += ((int)source[(3 + g) * cells + cell] >> 1) & 1;
            // the numeric bias row first when both types are present
            bool numeric = numericBlock >= 0 && (categoryBlock < 0 || j == 3);
            result = (float)(numeric ? 3 - categorical : categorical);
        }
    }
    else {
        bool category = categoryBlock >= 0 && k >= categoryBlock;
        int local = k - (category ? categoryBlock : numericBlock), g = local / 64, f = local % 64;
        int flags = (int)source[(3 + g) * cells + cell];
        if ((((flags >> 1) & 1) != 0) == category) {
            float s, c;
            sincosf(source[g * cells + cell] * (category ? categoryFreq : numericFreq)[g * 32 + f % 32], &s, &c);
            result = f < 32 ? s : c;
        }
    }
    input[i] = result;
}

}
