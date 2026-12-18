using Llm.Core.Model;
using Llm.Trainer.Corpus;
using Llm.Trainer.Training;

namespace Llm.Tests.Training;

public class TrainingRunTests
{
    private static (CorpusData Training, CorpusData Validation) Corpus() =>
        CorpusData.FromSentences(ToyGrammar.Generate(42), TrainingFixtures.Tokenizer).Split(0.1, TrainingFixtures.Tokenizer);

    [Fact]
    public void A_short_run_lowers_the_loss_far_below_a_uniform_guess()
    {
        var (training, validation) = Corpus();
        var progress = new List<TrainProgress>();

        var result = TrainingLoop.Train(
            ModelConfig.Default, training, validation, TrainOptions.Default with { Steps = 300, LogEvery = 100 }, progress.Add);

        Assert.Equal([0, 100, 200, 300], progress.Select(p => p.Step));
        Assert.True(progress[^1].TrainingLoss < progress[0].TrainingLoss, "The training loss should keep falling.");
        Assert.True(result.TrainingLoss < Math.Log(28) - 1.0, $"Training loss {result.TrainingLoss} is not clearly below ln 28.");
        Assert.True(result.ValidationLoss < Math.Log(28) - 1.0, $"Validation loss {result.ValidationLoss} is not clearly below ln 28.");
        Assert.Equal(result.TrainingLoss, progress[^1].TrainingLoss);
    }

    [Fact]
    public void The_same_options_give_the_same_weights_and_another_seed_gives_different_ones()
    {
        var (training, validation) = Corpus();
        var options = TrainOptions.Default with { Steps = 20, LogEvery = 20 };

        var first = TrainingLoop.Train(ModelConfig.Default, training, validation, options);
        var second = TrainingLoop.Train(ModelConfig.Default, training, validation, options);
        var other = TrainingLoop.Train(ModelConfig.Default, training, validation, options with { Seed = 43 });

        Assert.Equal(first.Weights.ToJson(), second.Weights.ToJson());
        Assert.NotEqual(first.Weights.ToJson(), other.Weights.ToJson());
    }

    [Fact]
    public void Training_keeps_the_parameter_names_shapes_and_count()
    {
        var (training, validation) = Corpus();

        var result = TrainingLoop.Train(
            ModelConfig.Default, training, validation, TrainOptions.Default with { Steps = 5, LogEvery = 5 });

        Assert.Equal(ParameterSpec.For(ModelConfig.Default).TotalCount, result.Weights.Spec.TotalCount);
        var reloaded = ModelWeights.FromJson(ModelConfig.Default, result.Weights.ToJson());
        Assert.Equal(result.Weights.ToJson(), reloaded.ToJson());
    }

    [Fact]
    public void A_diverging_run_throws_instead_of_returning_unusable_weights()
    {
        var (training, validation) = Corpus();

        var e = Assert.Throws<TrainingDivergedException>(() => TrainingLoop.Train(
            ModelConfig.Default, training, validation, TrainOptions.Default with { Steps = 20, LearningRate = 1e30f, LogEvery = 20 }));

        Assert.True(e.Step >= 1);
        Assert.Contains("not a finite number", e.Message);
    }

    [Theory]
    [InlineData(0, 16, 100)]
    [InlineData(10, 0, 100)]
    [InlineData(10, 16, 0)]
    public void Options_that_cannot_run_are_rejected(int steps, int batch, int logEvery)
    {
        var (training, validation) = Corpus();

        Assert.Throws<ArgumentOutOfRangeException>(() => TrainingLoop.Train(
            ModelConfig.Default, training, validation, TrainOptions.Default with { Steps = steps, BatchSize = batch, LogEvery = logEvery }));
    }

    [Fact]
    public void Generated_text_is_counted_against_the_grammar()
    {
        Assert.True(ToyGrammar.IsSentence("the cat ran."));
        Assert.False(ToyGrammar.IsSentence("the here."));
        Assert.Equal((2, 3), ToyGrammar.CountSentences("the cat ran. a dog hid away. the here. the f"));
    }
}
