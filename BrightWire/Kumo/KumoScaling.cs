using System;
using System.Linq;

namespace BrightWire.Kumo;

/// <summary>The four feature transformations used by the Kumo ensemble. Every fitted
/// statistic uses only the labeled prefix, including the outlier bounds and empirical ranks.</summary>
internal static class KumoScaling
{
    internal static (double Mean, double Std) Moments(double[] values, bool sample = false)
    {
        if (values.Length == 0)
            return (0, 0);
        // Scale the summands first so large finite values do not overflow the variance.
        double magnitude = values.Max(x => Math.Abs(x));
        if (magnitude == 0)
            return (0, 0);
        double mean = values.Average(x => x / magnitude);
        var squares = values.Sum(x => Math.Pow(x / magnitude - mean, 2));
        return (mean * magnitude, Math.Sqrt(squares / Math.Max(1, values.Length - (sample ? 1 : 0))) * magnitude);
    }

    internal static double[] Transform(double[] values, int n, int method)
    {
        var map = Fit(values[..n], method);
        return Array.ConvertAll(values, x => map(x));
    }

    internal static Func<double, double> Fit(double[] context, int method) => FitMap(context, method).Map;

    /// <summary>A fitted map and its numbers, for a CUDA provider's KumoMap kernel (CudaTransformerKernels): Kind 0 scale only,
    /// 1 identity, 2 constant power (A the constant), 3 power (A lambda, B mean, C std), 4 robust (A median, B scale), 5 rank (Knots, P)</summary>
    internal sealed record FittedMap(Func<double, double> Map, int Kind, double Mean, double Std, double Low, double High,
        double A, double B, double C, double[]? Knots, double[]? P);

    internal static FittedMap FitMap(double[] context, int method)
    {
        var fit = context.Where(double.IsFinite).ToArray();
        var (mean, std) = Moments(fit);
        double Scale(double x) => Math.Clamp((x - mean) / (std + 1e-6), -100, 100);
        fit = fit.Select(Scale).Order().ToArray();
        if (fit.Length == 0) return new(Scale, 0, mean, std, 0, 0, 0, 0, 0, null, null);

        int kind;
        double a = 0, b = 0, c = 0;
        double[]? knots = null, p = null;
        Func<double, double> map;
        switch (method) {
            case 0: map = x => x; kind = 1; break;
            case 1: map = PowerTransform(fit, out kind, out a, out b, out c); break;
            case 2: map = RobustTransform(fit, out a, out b); kind = 4; break;
            case 3: map = RankTransform(fit, out knots, out p); kind = 5; break;
            default: throw new ArgumentOutOfRangeException(nameof(method));
        }
        var observed = Array.ConvertAll(fit, x => map(x)).Where(double.IsFinite).ToArray();
        var (low, high) = Bounds(observed);
        var kept = observed.Where(x => x >= low && x <= high).ToArray();
        if (kept.Length > 0) (low, high) = Bounds(kept);
        return new(x => {
            if (double.IsNaN(x)) return x;
            double v = map(Scale(x)), tail = double.LogP1(Math.Abs(v));
            return Math.Clamp(v, low - tail, high + tail);
        }, kind, mean, std, low, high, a, b, c, knots, p);
    }

    static (double Low, double High) Bounds(double[] values)
    {
        var (mean, std) = Moments(values, true);
        var radius = 4 * Math.Max(1e-6, std);
        return (mean - radius, mean + radius);
    }

    static Func<double, double> RobustTransform(double[] sorted, out double median, out double scale)
    {
        double Quantile(double p)
        {
            double index = (sorted.Length - 1) * p;
            var floor = (int)index;
            return double.Lerp(sorted[floor], sorted[(int)Math.Ceiling(index)], index - floor);
        }
        double center = Quantile(0.5), spread = Quantile(0.75) - Quantile(0.25);
        (median, scale) = (center, spread);
        return x => {
            var z = (x - center) / (spread == 0 ? 1 : spread);
            return z / double.Hypot(1, z / 3);
        };
    }

    static Func<double, double> PowerTransform(double[] fit, out int kind, out double lambdaFitted, out double meanFitted, out double stdFitted)
    {
        if (fit[0] == fit[^1]) {
            (kind, lambdaFitted, meanFitted, stdFitted) = (2, fit[0], 0, 0);
            return x => x - fit[0];
        }
        static double TransformValue(double x, double lambda)
        {
            var exponent = x < 0 ? 2 - lambda : lambda;
            var log = double.LogP1(Math.Abs(x));
            return Math.CopySign(Math.Abs(exponent) < 1e-12 ? log : double.ExpM1(exponent * log) / exponent, x);
        }

        double jacobian = fit.Sum(x => Math.CopySign(double.LogP1(Math.Abs(x)), x));
        double Likelihood(double lambda)
        {
            var transformed = Array.ConvertAll(fit, x => TransformValue(x, lambda));
            var std = Moments(transformed).Std;
            return std > 0 && double.IsFinite(std) ? -fit.Length * Math.Log(std) + (lambda - 1) * jacobian : double.NegativeInfinity;
        }
        double logRange = double.LogP1(20 * Math.Max(Math.Abs(fit[0]), Math.Abs(fit[^1])));
        // Keep transformed magnitudes and their squares representable in binary64.
        const double epsilon = 2.220446049250313e-16, smallestNormal = 2.2250738585072014e-308;
        double left = (Math.Log(smallestNormal) - Math.Log(epsilon)) / (2 * logRange);
        double right = (Math.Log(double.MaxValue) + Math.Log(epsilon)) / (2 * logRange);
        if (fit[^1] < 0)
            (left, right) = (2 - right, 2 - left);
        else if (fit[0] < 0) {
            left = Math.Max(left, 2 - right);
            right = Math.Min(right, 2 - left);
        }
        const double ratio = 0.6180339887498949;
        double a = right - ratio * (right - left), b = left + ratio * (right - left);
        double fa = Likelihood(a), fb = Likelihood(b);
        for (int i = 0; i < 44; i++) {
            if (fa < fb) {
                left = a;
                (a, fa) = (b, fb);
                b = left + ratio * (right - left);
                fb = Likelihood(b);
            }
            else {
                right = b;
                (b, fb) = (a, fa);
                a = right - ratio * (right - left);
                fa = Likelihood(a);
            }
        }
        var lambda = (left + right) / 2;
        var (mean, std) = Moments(Array.ConvertAll(fit, x => TransformValue(x, lambda)));
        (kind, lambdaFitted, meanFitted, stdFitted) = (3, lambda, mean, std);
        return x => Math.Clamp((TransformValue(x, lambda) - mean) / (std == 0 ? 1 : std), -1e150, 1e150);
    }

    static Func<double, double> RankTransform(double[] sorted, out double[] knotsFitted, out double[] probabilities)
    {
        var groups = sorted.GroupBy(x => x).ToArray();
        var knots = groups.Select(g => g.Key).ToArray();
        var p = new double[knots.Length];
        int start = 0;
        for (int i = 0; i < groups.Length; i++) {
            int end = start + groups[i].Count();
            p[i] = (start + (double)end) / (2 * sorted.Length);
            start = end;
        }
        const int maxKnots = 8192;
        if (knots.Length > maxKnots) {
            double low = NormalQuantile(p[0]), high = NormalQuantile(p[^1]);
            var retained = new int[maxKnots];
            retained[^1] = knots.Length - 1;
            for (int i = 1; i < retained.Length - 1; i++) {
                var z = Lerp(low, high, i / (double)(maxKnots - 1));
                var probability = Ndtr(z);
                var index = Array.BinarySearch(p, probability);
                if (index < 0) {
                    index = Math.Clamp(~index, 1, p.Length - 1);
                    if (probability - p[index - 1] < p[index] - probability)
                        index--;
                }
                retained[i] = index;
            }
            var distinct = retained.Distinct().ToArray();
            knots = Array.ConvertAll(distinct, i => knots[i]);
            p = Array.ConvertAll(distinct, i => p[i]);
        }
        (knotsFitted, probabilities) = (knots, p);
        return x => {
            int index = Array.BinarySearch(knots, x);
            if (index >= 0)
                return NormalQuantile(p[index]);
            int right = ~index;
            if (right == 0 || right == knots.Length)
                return NormalQuantile(right == 0 ? p[0] : p[^1]);
            var t = (x - knots[right - 1]) / (knots[right] - knots[right - 1]);
            return NormalQuantile(Lerp(p[right - 1], p[right], t));
        };
    }

    // Multiply-adds here are fused (Math.FusedMultiplyAdd: one IEEE rounding, a single instruction on x64 with FMA3 and on ARM64,
    // the same numbers in software elsewhere - never machine dependent), as CUDA's fma in the KumoMap kernel (transformer.cu),
    // so the CPU and the device give the same maps.

    // torch.lerp's form, as NVIDIA's RankGaussian interpolates (_batched_interp): from the nearer end, exact at both ends
    internal static double Lerp(double a, double b, double w)
        => Math.Abs(w) < 0.5 ? Math.FusedMultiplyAdd(w, b - a, a) : Math.FusedMultiplyAdd(a - b, 1 - w, b);

    // c[0] x^n + ... + c[n] by Horner's rule
    static double Horner(double x, ReadOnlySpan<double> c)
    {
        double v = c[0];
        for (int i = 1; i < c.Length; i++) v = Math.FusedMultiplyAdd(v, x, c[i]);
        return v;
    }

    // The standard normal quantile by Wichura's AS241 (PPND16, Applied Statistics 37, 1988), relative error about 1e-16: NVIDIA's
    // RankGaussian uses an exact inverse too (torch.special.ndtri). It replaces a 32-step bisection on the Abramowitz-Stegun
    // 26.2.17 tail (errors to 7.5e-8) - now the same accuracy and no exp at all.
    internal static double NormalQuantile(double p)
    {
        double q = p - 0.5;
        if (Math.Abs(q) <= 0.425) {
            double r = Math.FusedMultiplyAdd(-q, q, 0.180625);
            return q * Horner(r, CentralNumerator) / Horner(r, CentralDenominator);
        }
        double s = Math.Sqrt(-Math.Log(q < 0 ? p : 1 - p)), value;
        if (s <= 5) {
            s -= 1.6;
            value = Horner(s, NearNumerator) / Horner(s, NearDenominator);
        }
        else {
            s -= 5;
            value = Horner(s, FarNumerator) / Horner(s, FarDenominator);
        }
        return q < 0 ? -value : value;
    }

    // AS241's coefficients, the highest power first
    static ReadOnlySpan<double> CentralNumerator => [2509.0809287301226727, 33430.575583588128105, 67265.770927008700853,
        45921.953931549871457, 13731.693765509461125, 1971.5909503065514427, 133.14166789178437745, 3.387132872796366608];
    static ReadOnlySpan<double> CentralDenominator => [5226.495278852545925, 28729.085735721942674, 39307.89580009271061,
        21213.794301586595867, 5394.1960214247511077, 687.1870074920579083, 42.313330701600911252, 1.0];
    static ReadOnlySpan<double> NearNumerator => [7.7454501427834140764e-4, 0.0227238449892691845833, 0.24178072517745061177,
        1.27045825245236838258, 3.64784832476320460504, 5.7694972214606914055, 4.6303378461565452959, 1.42343711074968357734];
    static ReadOnlySpan<double> NearDenominator => [1.05075007164441684324e-9, 5.475938084995344946e-4, 0.0151986665636164571966,
        0.14810397642748007459, 0.68976733498510000455, 1.6763848301838038494, 2.05319162663775882187, 1.0];
    static ReadOnlySpan<double> FarNumerator => [2.01033439929228813265e-7, 2.71155556874348757815e-5, 0.0012426609473880784386,
        0.026532189526576123093, 0.29656057182850489123, 1.7848265399172913358, 5.4637849111641143699, 6.6579046435011037772];
    static ReadOnlySpan<double> FarDenominator => [2.04426310338993978564e-15, 1.4215117583164458887e-7, 1.8463183175100546818e-5,
        7.868691311456132591e-4, 0.0148753612908506148525, 0.13692988092273580531, 0.59983220655588793769, 1.0];

    // The standard normal CDF, for spacing the retained knots of a rank map with more than 8,192 distinct values as NVIDIA's
    // RankGaussian spaces them (torch.special.ndtr): Cephes' ndtr, erf and erfc (Moshier; SciPy's copy), polynomials fused.
    // It replaces the Abramowitz-Stegun 26.2.17 tail (errors to 7.5e-8).
    internal static double Ndtr(double a)
    {
        double x = a * Math.Sqrt(0.5), z = Math.Abs(x);
        if (z < Math.Sqrt(0.5))
            return Math.FusedMultiplyAdd(0.5, Erf(x), 0.5);
        double y = 0.5 * Erfc(z);
        return x > 0 ? 1 - y : y;
    }

    static double Erf(double x)
    {
        if (x < 0) return -Erf(-x);
        if (x > 1) return 1 - Erfc(x);
        double z = x * x;
        return x * Horner(z, ErfNumerator) / LeadingOne(z, ErfDenominator);
    }

    static double Erfc(double a)
    {
        double x = Math.Abs(a);
        if (x < 1) return 1 - Erf(a);
        double z = -a * a;
        if (z < -MaxLog) return a < 0 ? 2 : 0;
        z = Math.Exp(z);
        double y = x < 8
            ? z * Horner(x, ErfcNearNumerator) / LeadingOne(x, ErfcNearDenominator)
            : z * Horner(x, ErfcFarNumerator) / LeadingOne(x, ErfcFarDenominator);
        if (a < 0) y = 2 - y;
        return y != 0 ? y : a < 0 ? 2 : 0;
    }

    // Cephes' p1evl: a polynomial whose leading coefficient 1 is left out of c
    static double LeadingOne(double x, ReadOnlySpan<double> c)
    {
        double v = x + c[0];
        for (int i = 1; i < c.Length; i++) v = Math.FusedMultiplyAdd(v, x, c[i]);
        return v;
    }

    static readonly double MaxLog = Math.Log(double.MaxValue);

    // Cephes' erf / erfc coefficients (T, U, P, Q, R, S), the highest power first
    static ReadOnlySpan<double> ErfNumerator => [9.60497373987051638749E0, 9.00260197203842689217E1, 2.23200534594684319226E3,
        7.00332514112805075473E3, 5.55923013010394962768E4];
    static ReadOnlySpan<double> ErfDenominator => [3.35617141647503099647E1, 5.21357949780152679795E2, 4.59432382970980127987E3,
        2.26290000613890934246E4, 4.92673942608635921086E4];
    static ReadOnlySpan<double> ErfcNearNumerator => [2.46196981473530512524E-10, 5.64189564831068821977E-1, 7.46321056442269912687E0,
        4.86371970985681366614E1, 1.96520832956077098242E2, 5.26445194995477358631E2, 9.34528527171957607540E2,
        1.02755188689515710272E3, 5.57535335369399327526E2];
    static ReadOnlySpan<double> ErfcNearDenominator => [1.32281951154744992508E1, 8.67072140885989742329E1, 3.54937778887819891062E2,
        9.75708501743205489753E2, 1.82390916687909736289E3, 2.24633760818710981792E3, 1.65666309194161350182E3,
        5.57535340817727675546E2];
    static ReadOnlySpan<double> ErfcFarNumerator => [5.64189583547755073984E-1, 1.27536670759978104416E0, 5.01905042251180477414E0,
        6.16021097993053585195E0, 7.40974269950448939160E0, 2.97886665372100240670E0];
    static ReadOnlySpan<double> ErfcFarDenominator => [2.26052863220117276590E0, 9.39603524938001434673E0, 1.20489539808096656605E1,
        1.70814450747565897222E1, 9.60896809063285878198E0, 3.36907645100081516050E0];
}
