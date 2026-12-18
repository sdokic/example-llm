using Llm.Core.Model;
using Llm.Core.Sampling;
using Llm.Core.Tokenization;
using Llm.Trainer.Corpus;

namespace Llm.Tests.Training;

/// <summary>Small fixed inputs shared by the training tests. Nothing here reads data/weights.json.</summary>
internal static class TrainingFixtures
{
    public static readonly CharTokenizer Tokenizer = new();

    /// <summary>Seeded random weights where gains and biases are also moved off their initial 1 and 0, so no tensor is trivial.</summary>
    public static ModelWeights NoisyWeights(long seed)
    {
        var weights = ModelWeights.CreateRandom(ModelConfig.Default, seed);
        var rng = new DeterministicRandom(seed + 1000);
        foreach (var parameter in weights.Spec.Parameters)
        {
            var isGainOrBias = parameter.Name.Contains(".gain", StringComparison.Ordinal)
                               || parameter.Name.Contains(".bias", StringComparison.Ordinal)
                               || parameter.Name is ParamNames.B1 or ParamNames.B2;
            if (!isGainOrBias)
            {
                continue;
            }

            var data = weights.Get(parameter.Name).Data;
            for (var i = 0; i < data.Length; i++)
            {
                data[i] += (float)(rng.NextGaussian() * 0.1);
            }
        }

        return weights;
    }

    /// <summary>Three short windows of different lengths, so the check covers padding-free batches of unequal windows.</summary>
    public static int[][] Batch() =>
    [
        Tokenizer.Encode("the cat ran. a d"),
        Tokenizer.Encode("a fox hid away."),
        Tokenizer.Encode("the owl sat."),
    ];

    public static CorpusData SmallCorpus() => CorpusData.FromSentences(
        [
            "the cat ran.", "the dog sat.", "a fox hid.", "a hen ate.", "the owl dug.", "a pig ran home.",
            "the cat sat here.", "a dog hid away.", "the fox ate.", "a hen dug.",
        ],
        Tokenizer);
}
