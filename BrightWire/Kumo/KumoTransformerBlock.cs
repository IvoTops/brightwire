using System;

namespace BrightWire.Kumo;

/// <summary>A frozen affine projection in checkpoint layout (output channel first).</summary>
internal sealed class KumoLinear(float[] weight, float[] bias)
{
    internal float[] Weight => weight;
    internal float[] Bias => bias;

}

internal sealed partial class KumoTransformerBlock
{
    readonly int _width, _heads;
    readonly float[] _queryNorm, _memoryNorm, _mlpNorm;
    readonly float[]? _headScale, _rotaryFrequency;
    readonly KumoLinear _qkv, _output, _hidden, _down;
    readonly KumoLinear? _gateHidden, _gateOutput;

    internal KumoTransformerBlock(KumoWeights weights, int width, int heads, bool lengthScaling, float[]? rotaryFrequency = null)
    {
        _width = width;
        _heads = heads;
        _rotaryFrequency = rotaryFrequency;
        _queryNorm = weights.Read(width, ones: true);
        _memoryNorm = weights.Read(width, ones: true);
        _qkv = weights.Linear(width, 3 * width);
        if (lengthScaling)
            _headScale = weights.Read(heads, ones: true);
        if (rotaryFrequency != null) {
            _gateHidden = weights.Linear(width / heads, 64);
            _gateOutput = weights.Linear(64, width / heads);
        }
        _output = weights.Linear(width, width);
        _mlpNorm = weights.Read(width, ones: true);
        _hidden = weights.Linear(width, 2 * width);
        _down = weights.Linear(2 * width, width);
    }

    internal static void Gelu(Span<float> values)
    {
        // GELU(x) = x * Phi(x). Abramowitz and Stegun 7.1.26 approximates erf
        // with maximum absolute error below 1.5e-7.
        for (int i = 0; i < values.Length; i++) {
            var x = values[i];
            var z = MathF.Abs(x) * 0.7071067812f;
            var t = 1f / (1f + 0.3275911f * z);
            var tail = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * MathF.Exp(-z * z);
            values[i] = x * (x < 0 ? 0.5f * tail : 1f - 0.5f * tail);
        }
    }

}
