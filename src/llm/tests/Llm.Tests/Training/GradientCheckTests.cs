using Llm.Core.Training;
using Llm.Core.Model;
using Llm.Core.Sampling;
using Llm.Trainer.Training;

namespace Llm.Tests.Training;

/// <summary>
/// Finite-difference check of the hand-written backward pass, one test per parameter tensor (see the gradient-check skill).
/// numeric = (loss(w + e) - loss(w - e)) / (2e); relative error = |a - n| / max(1e-8, |a| + |n|).
/// </summary>
public class GradientCheckTests
{
    /// <summary>
    /// Step of the central difference. Larger than the skill's 1e-3 because the model runs in float: the loss has rounding
    /// noise of about 1e-7, and dividing by 2 * step turns that into an error of about 5e-6 in the numeric gradient.
    /// </summary>
    private const float Step = 1e-2f;

    /// <summary>Largest allowed relative error, as in the skill. Not loosened.</summary>
    private const double Tolerance = 1e-2;

    /// <summary>
    /// A difference below this passes even if the relative error is large: it is under the float noise of the numeric gradient
    /// (about 5e-6 at this step), so a relative error on such a tiny gradient says nothing.
    /// </summary>
    private const double AbsoluteFloor = 1e-5;

    /// <summary>
    /// The floor must not let a tensor pass without being tested: at least one checked element needs a gradient clearly above it.
    /// </summary>
    private const double MeaningfulGradient = 1e-4;

    public static TheoryData<string> TensorNames()
    {
        var data = new TheoryData<string>();
        foreach (var parameter in ParameterSpec.For(ModelConfig.Default).Parameters)
        {
            data.Add(parameter.Name);
        }

        return data;
    }

    [Theory]
    [MemberData(nameof(TensorNames))]
    public void Analytic_gradient_matches_finite_differences(string tensorName)
    {
        var weights = TrainingFixtures.NoisyWeights(7);
        var batch = TrainingFixtures.Batch();
        var (_, gradients) = Backward.LossAndGradients(weights, batch);

        var analytic = gradients[tensorName].Data;
        var values = weights.Get(tensorName).Data;
        var failures = new List<string>();
        var meaningful = 0;
        foreach (var index in IndicesToCheck(values.Length, seed: StableSeed(tensorName)))
        {
            var original = values[index];
            values[index] = original + Step;
            var up = Backward.Loss(weights, batch);
            values[index] = original - Step;
            var down = Backward.Loss(weights, batch);
            values[index] = original;

            var numeric = (up - down) / (2.0 * Step);
            var error = Math.Abs(analytic[index] - numeric) / Math.Max(1e-8, Math.Abs(analytic[index]) + Math.Abs(numeric));
            if (Math.Abs(analytic[index]) > MeaningfulGradient)
            {
                meaningful++;
            }

            if (!(error < Tolerance) && !(Math.Abs(analytic[index] - numeric) < AbsoluteFloor))
            {
                failures.Add($"{tensorName}[{index}]: analytic {analytic[index]:G6}, numeric {numeric:G6}, relative error {error:G3}");
            }
        }

        Assert.True(failures.Count == 0, "Gradient check failed:\n" + string.Join('\n', failures));
        Assert.True(meaningful > 0, $"{tensorName}: no checked element had a gradient above {MeaningfulGradient}, so the check proved nothing.");
    }

    /// <summary><c>string.GetHashCode</c> changes between runs, so the sampled indices would too. This one does not.</summary>
    private static int StableSeed(string name) => name.Aggregate(17, (hash, c) => unchecked((hash * 31) + c));

    [Fact]
    public void Every_tensor_has_a_nonzero_gradient_somewhere()
    {
        // Guards the check itself: a backward pass that returned all zeros would pass a check on a flat spot.
        var weights = TrainingFixtures.NoisyWeights(7);
        var (_, gradients) = Backward.LossAndGradients(weights, TrainingFixtures.Batch());
        foreach (var parameter in weights.Spec.Parameters)
        {
            Assert.Contains(gradients[parameter.Name].Data, v => Math.Abs(v) > 1e-6f);
        }
    }

    /// <summary>All indices of a small tensor (under 64 values); otherwise the first, the last and 20 seeded random ones.</summary>
    private static IEnumerable<int> IndicesToCheck(int length, int seed)
    {
        if (length < 64)
        {
            return Enumerable.Range(0, length);
        }

        var rng = new DeterministicRandom(seed);
        var indices = new SortedSet<int> { 0, length - 1 };
        while (indices.Count < 22)
        {
            indices.Add((int)(rng.NextUInt64() % (ulong)length));
        }

        return indices;
    }
}
