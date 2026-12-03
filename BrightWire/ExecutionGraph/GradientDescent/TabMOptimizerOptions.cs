using System;

namespace BrightWire.ExecutionGraph.GradientDescent
{
    /// <summary>Optional optimisers for the native TabM graph and plain feed forward networks. Not attaching one preserves the factory's optimiser.</summary>
    public enum TabMOptimizerMode
    {
        /// <summary>AdamW (decoupled weight decay) for every parameter, with the AdamW settings</summary>
        AdamW,

        /// <summary>Muon for the hidden weight matrices, AdamW (the auxiliary settings) for everything else</summary>
        Muon
    }

    /// <summary>
    /// Independent settings for the backbone and auxiliary parameters. Learning rates need separate tuning. The defaults are those
    /// of upstream's SingleDeviceMuonWithAuxAdam (KellerJordan/Muon, see ThirdParty/Muon/upstream.json): Muon lr 0.02, momentum
    /// 0.95, no decay; auxiliary Adam lr 3e-4, betas (0.9, 0.95), eps 1e-10, no decay
    /// </summary>
    public sealed record TabMOptimizerOptions
    {
        /// <summary>Which optimiser the backbone matrices get (the auxiliary parameters get AdamW either way)</summary>
        public TabMOptimizerMode Mode { get; init; } = TabMOptimizerMode.AdamW;

        /// <summary>Muon's learning rate, in units of spectral norm per update (upstream: 0.02)</summary>
        public float MuonLearningRate { get; init; } = 0.02f;

        /// <summary>Muon's decoupled weight decay: a weight times 1 - learning rate x this a step (upstream: 0)</summary>
        public float MuonWeightDecay { get; init; } = 0f;

        /// <summary>Muon's (Nesterov) momentum (upstream: 0.95)</summary>
        public float MuonMomentum { get; init; } = 0.95f;

        /// <summary>AdamW's learning rate (upstream's auxiliary Adam: 3e-4)</summary>
        public float AdamWLearningRate { get; init; } = 3e-4f;

        /// <summary>AdamW's decoupled weight decay on the weight matrices; biases, scales, embeddings and normalisation get none (upstream: 0)</summary>
        public float AdamWWeightDecay { get; init; } = 0f;

        /// <summary>AdamW's first moment decay (upstream: 0.9)</summary>
        public float AdamWBeta1 { get; init; } = 0.9f;

        /// <summary>AdamW's second moment decay (upstream's auxiliary Adam: 0.95; PyTorch's AdamW: 0.999)</summary>
        public float AdamWBeta2 { get; init; } = 0.95f;

        /// <summary>AdamW's epsilon, added to the root of the second moment (upstream's auxiliary Adam: 1e-10; PyTorch's AdamW: 1e-8)</summary>
        public float AdamWEpsilon { get; init; } = 1e-10f;

        internal void Validate()
        {
            if (!Enum.IsDefined(Mode))
                throw new ArgumentOutOfRangeException(nameof(Mode));
            Positive(MuonLearningRate, nameof(MuonLearningRate));
            Positive(AdamWLearningRate, nameof(AdamWLearningRate));
            Positive(AdamWEpsilon, nameof(AdamWEpsilon));
            NonNegative(MuonWeightDecay, nameof(MuonWeightDecay));
            NonNegative(AdamWWeightDecay, nameof(AdamWWeightDecay));
            Unit(MuonMomentum, nameof(MuonMomentum));
            Unit(AdamWBeta1, nameof(AdamWBeta1));
            Unit(AdamWBeta2, nameof(AdamWBeta2));
        }

        static void Positive(float value, string name)
        {
            if (!float.IsFinite(value) || value <= 0) throw new ArgumentOutOfRangeException(name);
        }
        static void NonNegative(float value, string name)
        {
            if (!float.IsFinite(value) || value < 0) throw new ArgumentOutOfRangeException(name);
        }
        static void Unit(float value, string name)
        {
            if (!float.IsFinite(value) || value < 0 || value >= 1) throw new ArgumentOutOfRangeException(name);
        }
    }
}
