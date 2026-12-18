using Llm.Core.Training;
using Llm.Core.Model;
using Llm.Trainer.Training;

namespace Llm.Tests.Training;

public class BackwardTests
{
    [Fact]
    public void Loss_equals_the_mean_of_minus_log_probability_of_the_target_from_Core()
    {
        var weights = TrainingFixtures.NoisyWeights(3);
        var batch = TrainingFixtures.Batch();
        var model = new Transformer(weights);

        var sum = 0.0;
        var count = 0;
        foreach (var window in batch)
        {
            var probabilities = model.Forward(window[..^1]).Probabilities;
            for (var t = 0; t < window.Length - 1; t++)
            {
                sum -= Math.Log(probabilities[t, window[t + 1]]);
                count++;
            }
        }

        var expected = sum / count;
        Assert.Equal(expected, Backward.Loss(weights, batch), 9);
        Assert.Equal(expected, Backward.LossAndGradients(weights, batch).Loss, 5);
    }

    [Fact]
    public void A_uniform_guess_has_loss_ln_28()
    {
        var weights = TrainingFixtures.NoisyWeights(3);
        Array.Clear(weights.Get(ParamNames.TokEmb).Data); // all logits become 0, so every token has probability 1/28

        Assert.Equal(Math.Log(28), Backward.Loss(weights, TrainingFixtures.Batch()), 5);
    }

    [Fact]
    public void Gradients_have_the_names_and_shapes_of_the_parameters()
    {
        var weights = TrainingFixtures.NoisyWeights(3);
        var (_, gradients) = Backward.LossAndGradients(weights, TrainingFixtures.Batch());

        foreach (var parameter in weights.Spec.Parameters)
        {
            Assert.Equal(parameter.Shape, gradients[parameter.Name].Shape);
        }

        Assert.Equal(weights.Spec.TotalCount, gradients.Spec.TotalCount);
        Assert.True(gradients.AllFinite());
    }

    [Fact]
    public void The_embedding_of_a_token_that_is_only_predicted_still_gets_a_gradient()
    {
        // The tied matrix is also the output projection, so a token that never appears in the input is still trained.
        var weights = TrainingFixtures.NoisyWeights(3);
        var window = TrainingFixtures.Tokenizer.Encode("abab");
        var (_, gradients) = Backward.LossAndGradients(weights, [window]);

        var embedding = gradients[ParamNames.TokEmb];
        var zRow = TrainingFixtures.Tokenizer.Encode("z")[0];
        Assert.Contains(embedding.Row(zRow).ToArray(), v => Math.Abs(v) > 1e-6f);
    }

    [Fact]
    public void Backward_does_not_change_the_weights_and_gives_the_same_answer_twice()
    {
        var weights = TrainingFixtures.NoisyWeights(3);
        var before = weights.ToJson();
        var batch = TrainingFixtures.Batch();

        var (loss1, grads1) = Backward.LossAndGradients(weights, batch);
        var (loss2, grads2) = Backward.LossAndGradients(weights, batch);

        Assert.Equal(before, weights.ToJson());
        Assert.Equal(loss1, loss2);
        foreach (var parameter in weights.Spec.Parameters)
        {
            Assert.Equal(grads1[parameter.Name].Data, grads2[parameter.Name].Data);
        }
    }

    [Fact]
    public void The_loss_is_the_mean_over_all_predictions_so_batch_order_does_not_matter()
    {
        var weights = TrainingFixtures.NoisyWeights(3);
        var batch = TrainingFixtures.Batch();
        var reversed = batch.Reverse().ToArray();

        Assert.Equal(Backward.Loss(weights, batch), Backward.Loss(weights, reversed), 9);
    }

    [Fact]
    public void Bad_input_is_rejected_with_a_clear_message()
    {
        var weights = TrainingFixtures.NoisyWeights(3);

        Assert.Throws<ArgumentException>(() => Backward.LossAndGradients(weights, []));
        Assert.Throws<ArgumentException>(() => Backward.LossAndGradients(weights, [[1]]));
    }

    [Fact]
    public void ModelWeights_Clone_shares_nothing_with_the_original()
    {
        var weights = TrainingFixtures.NoisyWeights(3);
        var copy = weights.Clone();
        var before = weights.ToJson();

        Assert.Equal(before, copy.ToJson());
        copy.Get(ParamNames.Wq).Data[0] += 1f;

        Assert.Equal(before, weights.ToJson());
        Assert.NotEqual(before, copy.ToJson());
    }

    [Fact]
    public void Clipping_scales_a_large_gradient_to_the_limit_and_leaves_a_small_one()
    {
        var weights = TrainingFixtures.NoisyWeights(3);
        var large = ModelGradients.Zeros(weights.Spec);
        large[ParamNames.Wq].Data[0] = 3f;
        large[ParamNames.Wq].Data[1] = 4f;

        var norm = large.ClipGlobalNorm(1.0);

        Assert.Equal(5.0, norm, 6);
        Assert.Equal(1.0, large.GlobalNorm(), 5);
        Assert.Equal(0.6f, large[ParamNames.Wq].Data[0], 5);

        var small = ModelGradients.Zeros(weights.Spec);
        small[ParamNames.Wq].Data[0] = 0.3f;
        small.ClipGlobalNorm(1.0);
        Assert.Equal(0.3f, small[ParamNames.Wq].Data[0]);
    }
}
