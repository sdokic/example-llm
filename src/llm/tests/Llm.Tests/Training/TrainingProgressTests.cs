using Llm.Core.Model;
using Llm.Trainer.Corpus;
using Llm.Trainer.Training;

namespace Llm.Tests.Training;

public class TrainingProgressTests
{
    private static (CorpusData Training, CorpusData Validation) Corpus() =>
        CorpusData.FromSentences(ToyGrammar.Generate(42), TrainingFixtures.Tokenizer).Split(0.1, TrainingFixtures.Tokenizer);

    [Fact]
    public void Step_zero_reports_the_random_starting_weights_and_a_loss_near_a_uniform_guess()
    {
        var (training, validation) = Corpus();
        var options = TrainOptions.Default with { Steps = 10, LogEvery = 10 };
        string? startJson = null;
        float startLoss = 0;

        TrainingLoop.Train(ModelConfig.Default, training, validation, options, p =>
        {
            if (p.Step == 0)
            {
                startJson = p.Weights.ToJson();
                startLoss = p.TrainingLoss;
                Assert.Equal(p.TrainingLoss, p.BatchLoss);
            }
        });

        Assert.Equal(ModelWeights.CreateRandom(ModelConfig.Default, options.Seed).ToJson(), startJson);
        Assert.InRange(startLoss, TrainingLoop.UniformLoss(ModelConfig.Default) - 0.5f, TrainingLoop.UniformLoss(ModelConfig.Default) + 1.5f);
    }

    [Theory]
    [InlineData(20, 10, new[] { 0, 10, 20 })]
    [InlineData(25, 10, new[] { 0, 10, 20, 25 })]
    [InlineData(5, 10, new[] { 0, 5 })]
    public void Progress_is_reported_at_step_zero_every_interval_and_the_last_step_without_duplicates(int steps, int every, int[] expected)
    {
        var (training, validation) = Corpus();
        var seen = new List<int>();

        TrainingLoop.Train(
            ModelConfig.Default, training, validation, TrainOptions.Default with { Steps = steps, LogEvery = every }, p => seen.Add(p.Step));

        Assert.Equal(expected, seen);
    }

    [Fact]
    public void Progress_carries_the_live_weights_that_change_between_reports()
    {
        var (training, validation) = Corpus();
        var snapshots = new List<string>();
        ModelWeights? first = null;

        TrainingLoop.Train(ModelConfig.Default, training, validation, TrainOptions.Default with { Steps = 20, LogEvery = 10 }, p =>
        {
            first ??= p.Weights;
            Assert.Same(first, p.Weights);
            snapshots.Add(p.Weights.ToJson());
        });

        Assert.Equal(3, snapshots.Count);
        Assert.Equal(3, snapshots.Distinct().Count());
    }

    [Fact]
    public void A_report_does_not_change_the_result()
    {
        var (training, validation) = Corpus();
        var options = TrainOptions.Default with { Steps = 30, LogEvery = 10 };

        var silent = TrainingLoop.Train(ModelConfig.Default, training, validation, options);
        var reported = TrainingLoop.Train(ModelConfig.Default, training, validation, options, _ => { });

        Assert.Equal(silent.Weights.ToJson(), reported.Weights.ToJson());
    }

    [Fact]
    public void A_token_cancelled_before_the_run_throws_and_reports_nothing()
    {
        var (training, validation) = Corpus();
        using var cts = new CancellationTokenSource();
        cts.Cancel();
        var calls = 0;

        Assert.Throws<OperationCanceledException>(() => TrainingLoop.Train(
            ModelConfig.Default, training, validation, TrainOptions.Default with { Steps = 50, LogEvery = 10 }, _ => calls++, cts.Token));
        Assert.Equal(0, calls);
    }

    [Fact]
    public void A_token_cancelled_during_the_run_stops_it_without_another_report()
    {
        var (training, validation) = Corpus();
        using var cts = new CancellationTokenSource();
        var steps = new List<int>();

        Assert.Throws<OperationCanceledException>(() => TrainingLoop.Train(
            ModelConfig.Default, training, validation, TrainOptions.Default with { Steps = 1000, LogEvery = 10 },
            p =>
            {
                steps.Add(p.Step);
                if (p.Step == 20)
                {
                    cts.Cancel();
                }
            },
            cts.Token));

        Assert.Equal([0, 10, 20], steps);
    }

    [Fact]
    public void The_uniform_loss_is_the_natural_log_of_the_vocabulary_size()
    {
        Assert.Equal((float)Math.Log(28), TrainingLoop.UniformLoss(ModelConfig.Default));
    }
}
