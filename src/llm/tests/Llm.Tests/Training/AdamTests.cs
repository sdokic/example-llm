using Llm.Core.Training;
using Llm.Core.Model;
using Llm.Trainer.Training;

namespace Llm.Tests.Training;

public class AdamTests
{
    [Fact]
    public void Two_steps_match_hand_computed_values()
    {
        // lr 0.1, beta1 0.9, beta2 0.999, epsilon 1e-8, one value with gradient 0.5, then -0.25.
        // Step 1: m = 0.05, v = 0.00025, mHat = 0.5, vHat = 0.25, update = 0.1 * 0.5 / 0.5 = 0.1.
        // Step 2: m = 0.02, v = 0.00031225, mHat = 0.02 / 0.19, vHat = 0.00031225 / 0.001999, update = 0.026634
        // downward again, because the momentum is still positive even though the new gradient is negative.
        var weights = TrainingFixtures.NoisyWeights(5);
        var start = weights.Get(ParamNames.TokEmb).Data[0];
        var other = weights.Get(ParamNames.TokEmb).Data[1];
        var adam = new Adam(0.1f);
        var gradients = ModelGradients.Zeros(weights.Spec);

        gradients[ParamNames.TokEmb].Data[0] = 0.5f;
        adam.Step(weights, gradients);
        Assert.Equal(start - 0.1f, weights.Get(ParamNames.TokEmb).Data[0], 5);

        gradients[ParamNames.TokEmb].Data[0] = -0.25f;
        adam.Step(weights, gradients);
        Assert.Equal(start - 0.1f - 0.026634f, weights.Get(ParamNames.TokEmb).Data[0], 5); // momentum is still positive

        Assert.Equal(2, adam.Steps);
        Assert.Equal(other, weights.Get(ParamNames.TokEmb).Data[1]); // zero gradient, zero moment: no movement
    }

    [Theory]
    [InlineData(0f)]
    [InlineData(-1f)]
    [InlineData(float.NaN)]
    public void A_learning_rate_that_is_not_positive_is_rejected(float learningRate) =>
        Assert.Throws<ArgumentOutOfRangeException>(() => new Adam(learningRate));
}
